import torch.nn as nn

# if isinstance(m, nn.Linear) (일반 MLP layer)
# nn.init.trunc_normal_(m.weight, std=0.02): 가중치를 정규분포(Normal distribution)에서 뽑되, 표준편차를 0.02로 설정하고, 평균에서 2 표준편차를 넘어가는 값은 잘라냄(Truncated). 값이 극단적으로 튀는 것을 방지
# nn.init.constant_(m.bias, 0): 편향(Bias)값은 처음부터 0으로 설정, 초기 뉴런의 출력이 편향 없이 오직 가중치의 합으로 결정되도록 함
# elif isinstance(m, nn.Embedding) (임베딩 layer)
# nn.init.uniform_(m.weight, -0.02, 0.02): 임베딩은 보통 값을 0 근처의 작은 균등분포(Uniform distribution)로 넓게 퍼뜨리는 것이 학습 초기 정보 추출에 유리함
# elif isinstance(m, nn.ParameterList) (앙상블/특수 텐서 관리)
# 이 부분은 TD-MPC2에서 Q-function 앙상블 등을 만들 때 사용하는 특수한 형태의 파라미터 리스트를 처리
# p.dim() == 3: 가중치가 3차원인 경우(보통 [앙상블 개수, 입력차원, 출력차원] 형태)를 찾아, 가중치와 편향을 각각 위와 동일한 규칙(trunc_normal, constant)으로 초기화
def weight_init(m):
	"""Custom weight initialization for TD-MPC2."""
	if isinstance(m, nn.Linear):
		nn.init.trunc_normal_(m.weight, std=0.02)
		if m.bias is not None:
			nn.init.constant_(m.bias, 0)
	elif isinstance(m, nn.Embedding):
		nn.init.uniform_(m.weight, -0.02, 0.02)

	elif isinstance(m, nn.ParameterList):
		for i,p in enumerate(m):
			if p.dim() == 3: # Linear
				nn.init.trunc_normal_(p, std=0.02) # Weight
				nn.init.constant_(m[i+1], 0) # Bias


def zero_(params):
	"""Initialize parameters to zero."""
	for p in params:
		p.data.fill_(0)
