import torch
import torch.nn.functional as F
import math


class KANLinear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        grid_size=5,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        enable_standalone_scale_spline=True,
        base_activation=torch.nn.SiLU,
        grid_eps=0.02,
        grid_range=[-1, 1],
    ):
        super(KANLinear, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        
        # 그리드 포인트는 grid_size개지만, 스플라인 연산을 위해 양 끝에 추가적인 포인트(Padding)가 필요(spline_order만큼). 그래서 실제 범위보다 넓은 배열을 만듦
        # 그리드(Grid)의 전체 범위는 [grid_range[0], grid_range[1]]를 포함하여 양쪽으로 더 뻗어 나가는 구조
        grid = (
            (
                torch.arange(-spline_order, grid_size + spline_order + 1) * h
                + grid_range[0]
            )
            .expand(in_features, -1) # 모델의 모든 입력 차원(뉴런 수)마다 각각 독립적인 활성화 함수를 갖게 하기 위해, 생성한 1차원 그리드 벡터를 in_features 개수만큼 똑같이 복사(확장)
            .contiguous() # expand를 사용하면 메모리 상에서 데이터가 띄엄띄엄 배치될 수 있음. 이를 메모리 상에 연속적으로(Contiguous) 재배치하여, 이후 계산 속도를 높이고 메모리 오류를 방지
        )

        # self.register_buffer("grid", grid) 
        # 학습 대상 제외 - grid는 모델이 스스로 학습해서 바꿔야 하는 가중치(Parameter)가 아니라, 고정된 값 혹은 내부 상태(Buffer) register_buffer에 등록하면 optimizer가 이 값을 업데이트하지 않음
        # 상태 저장 및 복원 - 모델을 torch.save()로 저장할 때 grid 값도 파일 안에 함께 저장됨. 나중에 load() 할 때도 자동으로 복원
        self.register_buffer("grid", grid)

        self.base_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))

        # 3차원 
        # 학습 가능한 비선형 함수(Spline)를 정의하는 계수들
        # 구조: [출력 차원, 입력 차원, (grid_size + spline_order)]
        # 입력 뉴런과 출력 뉴런을 잇는 각 연결마다 grid_size + spline_order개의 파라미터를 가짐
        self.spline_weight = torch.nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
        )

        # 스플라인 곡선의 크기(Scale)만 독립적으로 조절하는 별도의 파라미터 사용 여부
        if enable_standalone_scale_spline:
            self.spline_scaler = torch.nn.Parameter(
                torch.Tensor(out_features, in_features)
            )

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation() # instance 화, torch.nn.SiLU - 이건 클래스
        self.grid_eps = grid_eps

        self.reset_parameters()

    def reset_parameters(self):
        
        # Kaiming 초기화(He 초기화) 기법
        # 파이토치에서 _가 붙은 함수는 원본 데이터를 즉시 수정해라(In-place)라는 뜻
        # 파이토치는 SiLU나 ReLU와 같은 일반적인 함수를 쓸 때 기본적으로 a값을 math.sqrt(5)(약 2.23)로 설정해 둠
        # a는 사용하려는 활성화 함수(Activation Function)가 음수 영역에서 가지는 기울기(Negative Slope)를 의미
        torch.nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        
        with torch.no_grad():
            noise = (
                (
                    # 0에서 1 사이의 무작위 숫자
                    torch.rand(self.grid_size + 1, self.in_features, self.out_features)
                    - 1 / 2
                )
                * self.scale_noise
                / self.grid_size # grid_size가 커질수록(즉, 함수를 더 세밀하게 쪼갤수록) 노이즈 값을 더 작게
            )

            # 원하는 (x, y) 좌표들을 다 통과하는 부드러운 곡선을 그리려면, spline_weight(계수)를 각각 얼마로 설정해야 하는가를 계산
            self.spline_weight.data.copy_(
                (self.scale_spline if not self.enable_standalone_scale_spline else 1.0)
                * self.curve2coeff(
                    self.grid.T[self.spline_order : -self.spline_order], # 그리드 포인트들 중 양 끝의 패딩 구간을 제외한 실제 데이터 범위의 그리드만 가져옴
                    noise,
                )
            )
            if self.enable_standalone_scale_spline:
                # torch.nn.init.constant_(self.spline_scaler, self.scale_spline)
                torch.nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

    def b_splines(self, x: torch.Tensor):
        """
        Compute the B-spline bases for the given input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: B-spline bases tensor of shape (batch_size, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features

        grid: torch.Tensor = (
            self.grid
        )  # (in_features, grid_size + 2 * spline_order + 1)
        x = x.unsqueeze(-1)
 
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, : -(k + 1)])
                / (grid[:, k:-1] - grid[:, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (grid[:, k + 1 :] - x)
                / (grid[:, k + 1 :] - grid[:, 1:(-k)])
                * bases[:, :, 1:]
            )

        assert bases.size() == (
            x.size(0),
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        """
        Compute the coefficients of the curve that interpolates the given points.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            y (torch.Tensor): Output tensor of shape (batch_size, in_features, out_features).

        Returns:
            torch.Tensor: Coefficients tensor of shape (out_features, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features
        assert y.size() == (x.size(0), self.in_features, self.out_features)

        A = self.b_splines(x).transpose(0, 1)  # (in_features, batch_size, grid_size + spline_order)
        
        B = y.transpose(0, 1)  # (in_features, batch_size, out_features)
        
        # 최소자승법
        solution = torch.linalg.lstsq(A, B).solution  # (in_features, grid_size + spline_order, out_features)
        
        # 텐서의 차원 순서를 형태에 맞게 변경
        result = solution.permute(2, 0, 1)  # (out_features, in_features, grid_size + spline_order)

        # assert : True여야만 넘어감
        assert result.size() == (
            self.out_features,
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return result.contiguous()

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1)
            if self.enable_standalone_scale_spline
            else 1.0
        )

    def forward(self, x: torch.Tensor):
        assert x.size(-1) == self.in_features
        original_shape = x.shape
        x = x.reshape(-1, self.in_features)
        
        # 샘플별 정규화
        # max_val = x.abs().max(dim=1, keepdim=True)[0]
        # x = x / (max_val + 1e-6)

        base_output = F.linear(self.base_activation(x), self.base_weight)
        spline_output = F.linear(
            self.b_splines(x).view(x.size(0), -1),
            self.scaled_spline_weight.view(self.out_features, -1),
        )
        output = base_output + spline_output
        
        output = output.reshape(*original_shape[:-1], self.out_features)
        return output

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin=0.01):
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)

        splines = self.b_splines(x)  # (batch, in, coeff)
        splines = splines.permute(1, 0, 2)  # (in, batch, coeff)

        orig_coeff = self.scaled_spline_weight  # (out, in, coeff)
        orig_coeff = orig_coeff.permute(1, 2, 0)  # (in, coeff, out)

        # torch.bmm : 맨 앞의 차원(여기서는 in_features)을 기준으로, 나머지 2차원 행렬끼리 곱을 수행
        unreduced_spline_output = torch.bmm(splines, orig_coeff)  # (in, batch, out)
        unreduced_spline_output = unreduced_spline_output.permute(
            1, 0, 2
        )  # (batch, in, out)

        # sort each channel individually to collect data distribution
        # 입력값들을 크기순으로 정렬
        x_sorted = torch.sort(x, dim=0)[0]
        grid_adaptive = x_sorted[
            torch.linspace(
                0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device
            )
        ]

        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
        grid_uniform = (
            torch.arange(
                self.grid_size + 1, dtype=torch.float32, device=x.device
            ).unsqueeze(1)
            * uniform_step
            + x_sorted[0]
            - margin
        )

        grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
        grid = torch.concatenate(
            [
                grid[:1]
                - uniform_step
                * torch.arange(self.spline_order, 0, -1, device=x.device).unsqueeze(1),
                grid,
                grid[-1:]
                + uniform_step
                * torch.arange(1, self.spline_order + 1, device=x.device).unsqueeze(1),
            ],
            dim=0,
        )

        self.grid.copy_(grid.T)
        self.spline_weight.data.copy_(self.curve2coeff(x, unreduced_spline_output))

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        """
        Compute the regularization loss.

        This is a dumb simulation of the original L1 regularization as stated in the
        paper, since the original one requires computing absolutes and entropy from the
        expanded (batch, in_features, out_features) intermediate tensor, which is hidden
        behind the F.linear function if we want an memory efficient implementation.

        The L1 regularization is now computed as mean absolute value of the spline
        weights. The authors implementation also includes this term in addition to the
        sample-based regularization.
        """
        l1_fake = self.spline_weight.abs().mean(-1)
        regularization_loss_activation = l1_fake.sum()
        p = l1_fake / regularization_loss_activation
        regularization_loss_entropy = -torch.sum(p * p.log())
        return (
            regularize_activation * regularization_loss_activation
            + regularize_entropy * regularization_loss_entropy
        )


class KAN(torch.nn.Module):
    def __init__(
        self,
        layers_hidden, # 신경망의 층(Layer) 구조를 정의
        grid_size=3, # originally 5 # 활성화 함수를 근사하기 위한 그리드(격자)의 개수
        spline_order=3, # 스플라인(Spline) 함수의 차수
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=0.1, # originally 1.0
        base_activation=torch.nn.SiLU, # f(x) = base(x) + spline(x) 구조, 이때 기본 함수(base)로 사용할 활성화 함수를 지정
        grid_eps=0.02,
        grid_range=[-1, 1], # 스플라인이 적용될 데이터의 범위
    ):
        super(KAN, self).__init__() # super()는 부모 클래스를 지칭. 괄호 안에 KAN, self를 넣어줌으로써 만들고 있는 KAN 클래스의 부모 클래스를 찾아가서, 지금 생성 중인 객체(self)에 대해 __init__을 실행
        self.grid_size = grid_size
        self.spline_order = spline_order

        self.layers = torch.nn.ModuleList() # Pytorch에서 여러 개의 layer를 하나의 리스트처럼 묶어서 관리하기 위해 사용하는 특수한 컨테이너
        
        for in_features, out_features in zip(layers_hidden, layers_hidden[1:]): # input_dim, output_dim 연결
            
            self.layers.append(
                KANLinear(
                    in_features,
                    out_features,
                    grid_size=grid_size,
                    spline_order=spline_order,
                    scale_noise=scale_noise,
                    scale_base=scale_base,
                    scale_spline=scale_spline,
                    base_activation=base_activation,
                    grid_eps=grid_eps,
                    grid_range=grid_range,
                )
            )

    def forward(self, x: torch.Tensor, update_grid=False):
        
        for layer in self.layers:
            if update_grid:
                layer.update_grid(x)
            x = layer(x)
        return x

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        
        return sum(
            layer.regularization_loss(regularize_activation, regularize_entropy)
            for layer in self.layers
        )
