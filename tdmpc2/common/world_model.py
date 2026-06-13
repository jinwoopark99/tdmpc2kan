from copy import deepcopy

import torch
import torch.nn as nn

from common import layers, math, init
from common.spectral_value import DPLRQEnsemble
from tensordict import TensorDict
from tensordict.nn import TensorDictParams



class WorldModel(nn.Module):
	"""
	TD-MPC2 implicit world model architecture.
	Can be used for both single-task and multi-task experiments.
	"""

	def __init__(self, cfg):
		super().__init__()
		
		self.cfg = cfg
		if cfg.multitask:
			self._task_emb = nn.Embedding(len(cfg.tasks), cfg.task_dim, max_norm=1)
			self.register_buffer("_action_masks", torch.zeros(len(cfg.tasks), cfg.action_dim))
			for i in range(len(cfg.tasks)):
				self._action_masks[i, :cfg.action_dims[i]] = 1.
		
		# Encoder
		self._encoder = layers.enc(cfg)

		if cfg.Q == 'kan':
			if cfg.compile is True:
				print("Warning: Mixing MLP with KAN may not support torch.compile. Automatically disabling compilation.")
				cfg.compile = False

			if cfg.All_KAN is True:
				self._Qs = layers.KANEnsemble([layers.kan(cfg.latent_kan_dim + cfg.action_dim + cfg.task_dim, 2*[cfg.kan_dim], max(cfg.num_bins, 1)) for _ in range(cfg.num_q)])
			else:
				self._Qs = layers.KANEnsemble([layers.kan(cfg.latent_dim + cfg.action_dim + cfg.task_dim, 2*[cfg.kan_dim], max(cfg.num_bins, 1)) for _ in range(cfg.num_q)])
		elif cfg.Q == 'dplr':
			if cfg.compile is True:
				print("Warning: DPLR Q head uses linalg.solve; disabling torch.compile.")
				cfg.compile = False
			in_dim = cfg.latent_dim + cfg.action_dim + cfg.task_dim
			self._Qs = DPLRQEnsemble(
				num_q      = cfg.num_q,
				in_dim     = in_dim,
				feature_dim = cfg.latent_dim,
				num_bins   = max(cfg.num_bins, 1),
				rank       = cfg.dplr_rank,
				gamma      = self._get_gamma(cfg),
				dropout    = cfg.dropout,
			)
		else:
			self._Qs = layers.Ensemble([layers.mlp(cfg.latent_dim + cfg.action_dim + cfg.task_dim, 2*[cfg.mlp_dim], max(cfg.num_bins, 1), dropout=cfg.dropout) for _ in range(cfg.num_q)])
			
		# Dynamics
		if cfg.dynamics == 'kan':

			if cfg.All_KAN is True:
				self._dynamics = layers.kan(cfg.latent_kan_dim + cfg.action_dim + cfg.task_dim, 2*[cfg.kan_dim], cfg.latent_kan_dim)
			else:
				self._dynamics = layers.kan(cfg.latent_dim + cfg.action_dim + cfg.task_dim, 2*[cfg.kan_dim], cfg.latent_dim)
		else:
			self._dynamics = layers.mlp(cfg.latent_dim + cfg.action_dim + cfg.task_dim, 2*[cfg.mlp_dim], cfg.latent_dim, act=layers.SimNorm(cfg))
		
		# Reward
		if cfg.reward == 'kan':
			
			if cfg.All_KAN is True:
				self._reward = layers.kan(cfg.latent_kan_dim + cfg.action_dim + cfg.task_dim, 2*[cfg.kan_dim], max(cfg.num_bins, 1))
			else:
				self._reward = layers.kan(cfg.latent_dim + cfg.action_dim + cfg.task_dim, 2*[cfg.kan_dim], max(cfg.num_bins, 1))
		else:
			self._reward = layers.mlp(cfg.latent_dim + cfg.action_dim + cfg.task_dim, 2*[cfg.mlp_dim], max(cfg.num_bins, 1))
			
		# PI
		if cfg.pi == 'kan':
			
			if cfg.All_KAN is True:
				self._pi = layers.kan(cfg.latent_kan_dim + cfg.task_dim, 2*[cfg.kan_dim], 2*cfg.action_dim)
			else:
				self._pi = layers.kan(cfg.latent_dim + cfg.task_dim, 2*[cfg.kan_dim], 2*cfg.action_dim)
		else:
			self._pi = layers.mlp(cfg.latent_dim + cfg.task_dim, 2*[cfg.mlp_dim], 2*cfg.action_dim)

		# Terminate
		if cfg.termin == 'kan':
			
			if cfg.All_KAN is True:
				self._termination = layers.kan(cfg.latent_kan_dim + cfg.task_dim, 2*[cfg.kan_dim], 1) if cfg.episodic else None
			else:
				self._termination = layers.kan(cfg.latent_dim + cfg.task_dim, 2*[cfg.kan_dim], 1) if cfg.episodic else None
		else:
			self._termination = layers.mlp(cfg.latent_dim + cfg.task_dim, 2*[cfg.mlp_dim], 1) if cfg.episodic else None
			
		
		self.apply(init.weight_init)

		if cfg.Q == 'mlp':
			init.zero_(self._Qs.params["2", "weight"])

		if cfg.reward == 'mlp':
			init.zero_(self._reward[-1].weight)

		self.register_buffer("log_std_min", torch.tensor(cfg.log_std_min))
		self.register_buffer("log_std_dif", torch.tensor(cfg.log_std_max) - self.log_std_min)
		self.init()

	@staticmethod
	def _get_gamma(cfg) -> float:
		"""Compute the discount factor from config (mirrors TDMPC2._get_discount)."""
		ep_len = getattr(cfg, 'episode_length', 500)
		frac = ep_len / cfg.discount_denom
		gamma = min(max((frac - 1) / frac, cfg.discount_min), cfg.discount_max)
		return float(gamma)

	def init(self):

		# Q value Ensemble
		if self.cfg.Q in ('kan', 'dplr'):
			self._detach_Qs = deepcopy(self._Qs)
			self._target_Qs = deepcopy(self._Qs)

		else:
			# TensorDictParams : Q 앙상블 최적 연산 목적
			# self._Qs.params: 기본적으로 PyTorch 모듈은 자신의 가중치를 self.parameters()로 관리하지만, TD-MPC2는 이를 TensorDict 형식의 params 속성으로 관리
			# TensorDictParams(...): 이 객체는 모든 앙상블(num_q개)의 가중치를 하나의 거대한 텐서 메모리로 묶음
			# delattr & __dict__: 모델(_detach_Qs)이 원래 가지고 있던 가중치 저장소(상속받은 params)를 지워버리고, 우리가 만든 외부 텐서 저장소(self._detach_Qs_params)를 강제로 끼워 넣음
			
			# Create params
			self._detach_Qs_params = TensorDictParams(self._Qs.params.data, no_convert=True)
			self._target_Qs_params = TensorDictParams(self._Qs.params.data.clone(), no_convert=True)

			# Create modules
			with self._detach_Qs_params.data.to("meta").to_module(self._Qs.module):
				self._detach_Qs = deepcopy(self._Qs)
				self._target_Qs = deepcopy(self._Qs)

			# Assign params to modules
			# We do this strange assignment to avoid having duplicated tensors in the state-dict -- working on a better API for this
			delattr(self._detach_Qs, "params")
			self._detach_Qs.__dict__["params"] = self._detach_Qs_params
			delattr(self._target_Qs, "params")
			self._target_Qs.__dict__["params"] = self._target_Qs_params

	# Python의 Magic Method 중 하나로, 객체를 문자열로 표현할 때 호출
	# 모델 객체를 출력하거나 로그에 기록할 때 이 모델이 어떤 구조로 되어 있는지 한눈에 보여주는 요약 정보를 만드는 역할
	def __repr__(self):
		repr = 'TD-MPC2 World Model\n'
		modules = ['Encoder', 'Dynamics', 'Reward', 'Termination', 'Policy prior', 'Q-functions']
		for i, m in enumerate([self._encoder, self._dynamics, self._reward, self._termination, self._pi, self._Qs]):
			if m == self._termination and not self.cfg.episodic:
				continue
			repr += f"{modules[i]}: {m}\n"
		repr += "Learnable parameters: {:,}".format(self.total_params)
		return repr

	# @property: model.total_params()처럼 함수를 호출할 필요 없이, model.total_params라고 쓰기만 하면 바로 값이 계산되어 나옴
	# self.parameters(): 모델 내의 모든 가중치(weight)와 편향(bias) 텐서들을 가져옴
	# if p.requires_grad: 학습이 가능한(gradient 업데이트가 필요한) 파라미터만 골라냄 (학습을 고정시킨 모듈은 여기서 제외)
	# p.numel(): 파라미터 텐서 안에 들어있는 요소(element)의 총 개수를 반환 (예: 3x4 행렬이라면 12개)
 	# sum(...): 이 모든 개수를 합산
	# 모델 규모 확인 목적
	@property
	def total_params(self):
		return sum(p.numel() for p in self.parameters() if p.requires_grad)

	def to(self, *args, **kwargs):
		super().to(*args, **kwargs)
		self.init()
		return self

	def train(self, mode=True):
		"""
		Overriding `train` method to keep target Q-networks in eval mode.
		"""
		super().train(mode)
		self._target_Qs.train(False)
		return self

	def soft_update_target_Q(self):
		"""
		Soft-update target Q-networks using Polyak averaging.
		"""
		if self.cfg.Q in ('kan', 'dplr'):
			for target_param, source_param in zip(self._target_Qs.parameters(), self._Qs.parameters()):
				target_param.data.lerp_(source_param.data, self.cfg.tau)
		else:
			self._target_Qs_params.lerp_(self._detach_Qs_params, self.cfg.tau)

	def task_emb(self, x, task):
		"""
		Continuous task embedding for multi-task experiments.
		Retrieves the task embedding for a given task ID `task`
		and concatenates it to the input `x`.
		"""
		if isinstance(task, int):
			task = torch.tensor([task], device=x.device)
		emb = self._task_emb(task.long())
		if x.ndim == 3:
			emb = emb.unsqueeze(0).repeat(x.shape[0], 1, 1)
		elif emb.shape[0] == 1:
			emb = emb.repeat(x.shape[0], 1)
		return torch.cat([x, emb], dim=-1)

	def encode(self, obs, task):
		"""
		Encodes an observation into its latent representation.
		This implementation assumes a single state-based observation.
		"""
		if self.cfg.multitask:
			obs = self.task_emb(obs, task)
		if self.cfg.obs == 'rgb' and obs.ndim == 5:
			return torch.stack([self._encoder[self.cfg.obs](o) for o in obs])
		return self._encoder[self.cfg.obs](obs)

	def next(self, z, a, task):
		"""
		Predicts the next latent state given the current latent state and action.
		"""
		if self.cfg.multitask:
			z = self.task_emb(z, task)
		z = torch.cat([z, a], dim=-1)
		return self._dynamics(z)

	def reward(self, z, a, task):
		"""
		Predicts instantaneous (single-step) reward.
		"""
		if self.cfg.multitask:
			z = self.task_emb(z, task)
		z = torch.cat([z, a], dim=-1)
		return self._reward(z)
	
	def termination(self, z, task, unnormalized=False):
		"""
		Predicts termination signal.
		"""
		assert task is None
		if self.cfg.multitask:
			z = self.task_emb(z, task)
		if unnormalized:
			return self._termination(z)
		return torch.sigmoid(self._termination(z))
		

	def pi(self, z, task):
		"""
		Samples an action from the policy prior.
		The policy prior is a Gaussian distribution with
		mean and (log) std predicted by a neural network.
		"""
		if self.cfg.multitask:
			z = self.task_emb(z, task)

		# Gaussian policy prior
		mean, log_std = self._pi(z).chunk(2, dim=-1)
		log_std = math.log_std(log_std, self.log_std_min, self.log_std_dif)
		eps = torch.randn_like(mean)

		if self.cfg.multitask: # Mask out unused action dimensions
			mean = mean * self._action_masks[task]
			log_std = log_std * self._action_masks[task]
			eps = eps * self._action_masks[task]
			action_dims = self._action_masks.sum(-1)[task].unsqueeze(-1)
		else: # No masking
			action_dims = None

		log_prob = math.gaussian_logprob(eps, log_std)

		# Scale log probability by action dimensions
		size = eps.shape[-1] if action_dims is None else action_dims
		scaled_log_prob = log_prob * size

		# Reparameterization trick
		action = mean + eps * log_std.exp()
		mean, action, log_prob = math.squash(mean, action, log_prob)

		entropy_scale = scaled_log_prob / (log_prob + 1e-8)
		info = TensorDict({
			"mean": mean,
			"log_std": log_std,
			"action_prob": 1.,
			"entropy": -log_prob,
			"scaled_entropy": -log_prob * entropy_scale,
		})
		return action, info

	def Q(self, z, a, task, return_type='min', target=False, detach=False):
		"""
		Predict state-action value.
		`return_type` can be one of [`min`, `avg`, `all`]:
			- `min`: return the minimum of two randomly subsampled Q-values.
			- `avg`: return the average of two randomly subsampled Q-values.
			- `all`: return all Q-values.
		`target` specifies whether to use the target Q-networks or not.
		"""
		assert return_type in {'min', 'avg', 'all'}

		if self.cfg.multitask:
			z = self.task_emb(z, task)

		z = torch.cat([z, a], dim=-1)
		if target:
			qnet = self._target_Qs
		elif detach:
			qnet = self._detach_Qs
		else:
			qnet = self._Qs
		out = qnet(z)

		if return_type == 'all':
			return out

		# 앙상블(예: 5개 모델) 중에서 무작위로 2개의 모델을 선택,
		# 매번 다른 모델 조합을 사용하여 과적합을 방지하고, 보수적인 가치 평가를 하기 위한 TD-MPC2의 전략
		# Random Permutation(무작위 순열)
		qidx = torch.randperm(self.cfg.num_q, device=out.device)[:2]
		
		# TD-MPC2는 Q값을 직접 출력하는 대신 Two-hot 분포를 사용하여 확률적 분포로 값을 예측
		# two_hot_inv는 이 확률 분포를 다시 실제 스칼라 Q값으로 변환(Inversion)하는 함수
		Q = math.two_hot_inv(out[qidx], self.cfg)
		if return_type == "min":
			return Q.min(0).values
		return Q.sum(0) / 2
