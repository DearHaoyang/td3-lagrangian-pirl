# Finite-horizon control and the residual

The [2025 formulation](https://doi.org/10.1109/ITSC60802.2025.11423639) uses a binary survival event, a PDE loss for each critic and a residual constraint for the actor. This page specifies the v2 discretization and approximations. See [sources](sources.md) for the DQN-PIRL and TD3 baselines.

## 1. State and event

For an episode lasting $N$ control intervals of length $\Delta t$, the code stores $s=(x,\tau)$ and sets $\tau=(N-k)\Delta t$ after tick $k$. The mathematical ordering $(\tau,x)$ is equivalent. The tensor layout is fixed by [`S`](../src/td3_pirl/physics.py).

| Index | Quantity | Units |
| --- | --- | --- |
| 0 | Longitudinal body speed $v_x$ | m/s |
| 1 | Sideslip $\beta=\operatorname{atan2}(v_y,v_x)$ | rad |
| 2 | Vehicle yaw rate $r$ | rad/s |
| 3 | Signed lateral offset $e$ from the route | m |
| 4 | Heading error $\psi$ relative to the tangent | rad |
| 5–14 | Five pairs $(X_j,Y_j)$ ahead of the projection, in the road tangent frame | m |
| 15 | Remaining time $\tau$ | s |

CARLA yaw and vehicle angular velocity are converted from degrees at the interface. Positive lateral displacement follows the road normal $(-\sin\theta,\cos\theta)$ in CARLA's planar coordinates. The route follows one lane through the turn. The policy and the PDE see identical units. Fixed feature scaling occurs inside the networks, so autograd includes its chain rule.

The open safe set is $C=\{x:|e|<E,\ v_x>v_{\min}\}$. Leaving $C$ at any observed tick ends the episode with zero reward. Reaching the final tick in $C$ gives one. Intermediate rewards are zero. These rules give

$$
J^\pi_N(x)=\Pr_\pi\{x_k\in C,\ k=0,\ldots,N\mid x_0=x\}
          =\mathbb E_\pi\!\left[\sum_{k=1}^N R_k\mid x_0=x\right].
$$

The equality uses a single possible unit reward and discount one. The first exit takes priority at the terminal corner. Both scenarios use this event. Town02 drops the historical world-coordinate finish line so the event is specified by the observation and remaining time alone. The empirical rate averages over the chosen distribution of initial states and horizons.

## 2. From the generator to a training residual

For the local Itô model $dX=f(X,a)dt+\Sigma(X,a)dW$ and $d\tau=-dt$, expand $\mathbb E[V(X_{t+h},\tau-h)]-V(x,\tau)$ to first order in $h$. The noise has mean zero and covariance $h\Sigma\Sigma^\top$. Dividing by $h$ gives

$$
\mathcal A^a V=-V_\tau+f^\top\nabla_x V+
\tfrac12\operatorname{tr}(\Sigma\Sigma^\top\nabla_x^2 V).
$$

The continuous optimality equation is $\sup_a\mathcal A^a V^*=0$ in the interior, with $V(x,0)=1$ for $x\in C$ and $V=0$ on exit. For policy evaluation, replace the supremum by the policy expectation. Sampled safety at ticks and continuous first exit may differ between ticks.

V2 applies a local consistency penalty to each smooth, action-conditioned critic. With five optional independent noise amplitudes $\sigma_i$, its residual is

$$
R_j(s,a)=-\partial_\tau Q_j+
\sum_{i=0}^{14} f_i\,\partial_{x_i}Q_j+
\tfrac12\sum_{i=0}^{4}\sigma_i^2\,\partial_{x_i x_i}Q_j.
$$

All partials hold the action fixed. The settings in `configs/` use zero diffusion. Nonzero amplitudes enable exact diagonal second derivatives, with no noise injected into controls or CARLA. The critic residual is a surrogate for the state-value equation. At a finite control interval, the action-conditioned function need not solve the optimal state-value PDE. A small residual alone cannot certify safety.

## 3. Local drift

The bicycle approximation uses $v_y=v_x\tan\beta$ and $\delta=(70\pi/180)a_s$ for the normalized steering command $a_s$. The throttle command is $a_t$. Let $l_f=1.34$, $l_r=1.30$ m, $m=1265$ kg and $I_z=2093$ kg m². Using the baseline tire and drive parameters,

$$
\begin{aligned}
\alpha_f&=\delta-\operatorname{atan2}(v_y+l_f r,v_x),&
\alpha_r&=\operatorname{atan2}(l_r r-v_y,v_x),\\
F_i&=16000\sin(1.2\arctan(B_i\alpha_i)),&
(B_f,B_r)&=(5.579,7.579),\\
F_x&=(550\cdot3.45\cdot0.919/0.34)a_t-50-0.5v_x^2,\\
\dot v_x&=(F_x-F_f\sin\delta)/m+v_y r,&
\dot v_y&=(F_r+F_f\cos\delta)/m-v_x r,\\
\dot\beta&=(v_x\dot v_y-v_y\dot v_x)/(v_x^2+v_y^2),&
\dot r&=(l_f F_f\cos\delta-l_r F_r)/I_z .
\end{aligned}
$$

Differentiating `atan2` retains longitudinal acceleration in the sideslip equation. From a circle tangent at the projection and passing through the first preview point, $\kappa=2Y_1/(X_1^2+Y_1^2)$. The Frenet equations are

$$
\dot e=v_x\sin\psi+v_y\cos\psi,\qquad
\dot\ell=\frac{v_x\cos\psi-v_y\sin\psi}{1-\kappa e},\qquad
\dot\psi=r-\kappa\dot\ell .
$$

Preview coefficients $f_5,\ldots,f_{14}$ are frozen over this local derivative. The environment recomputes the preview each tick. This omits variation of upcoming road geometry in the generator. Numerical floors are $10^{-3}$ m/s for $v_x$, $10^{-6}$ m² for the squared preview distance and $0.1$ for $1-\kappa e$. The last floor regularizes a near-singular road projection. The model approximates vehicle dynamics and the steering conversion.

## 4. TD3 and the constrained objective

The replay buffer stores the physical command sent to the vehicle. The continuous actor maps logits through $\tanh$ and then applies scales $(0.8,0.2)$ and offset $(0,0.8)$. Gaussian exploration and clipped target noise operate before this affine map, in the normalized action coordinates after $\tanh$. Clip there to $[-1,1]$.

For a target action $a'$ drawn from the smoothed target policy, use

$$
y=R+(1-d)\,\mathbb E_{a'}\left[
\operatorname{clip}_{[0,1]}\!\left(\min_{j=1,2}Q'_j(s',a')\right)\right].
$$

The single-sample continuous estimate uses one noise draw. Only the bootstrap is clipped to the range of the binary return. True termination $d=1$ removes the bootstrap. External truncation leaves it active. All target calculations use stopped gradients.

For each critic, minimize

$$
L_j=\mathbb E_D[(Q_j-y)^2]+w_P\mathbb E_{\mu,\pi}[R_j^2]
+w_B\left(\mathbb E_{T,\pi}[(Q_j-1)^2]+\mathbb E_{U,\pi}[Q_j^2]\right).
$$

$D$ is a uniform replay minibatch. Interior states are resampled with replacement from its starting states using weights $1+b\max(|e|/E,v_{\min}/v_x)^2$. The empirical distribution $\mu$ intentionally emphasizes near-boundary states. $T$ sets their time to zero. $U$ pools three equally sized copies with $e=-E$, $e=E$ or $v_x=v_{\min}$ at positive time. Each critic sees the current policy with actor gradients disabled. The logged critic losses sum the two networks.

For the delayed actor update, freeze critic parameters and let $g=\mathbb E_{\mu,\pi}[R_1^2]$. Minimize

$$
L_\pi=-\mathbb E_{D,\pi}[Q_1]+w_k\lambda_k(g-\epsilon).
$$

There are two distinct differentiation steps. To compute the PDE partials, pass a separate state leaf to $Q_j$ while passing the original action $a=\pi_\phi(s)$. To differentiate the constraint with respect to $\phi$, keep the action graph in both $Q_1$ and $f$. For the continuous policy,

$$
\nabla_\phi g=\mathbb E_\mu[2R_1(\nabla_\phi\pi_\phi)^\top\nabla_a R_1],
\quad
\nabla_a R_1=-Q_{1,\tau a}+(\nabla_a f)^\top\nabla_x Q_1
+\sum_i f_i\nabla_a Q_{1,x_i}
+\tfrac12\sum_i\sigma_i^2\nabla_a Q_{1,x_i x_i}.
$$

The last term requires mixed third derivatives. SiLU activations, independent samples and `create_graph=True` support these derivatives. No derivative through the simulator is required.

The **discrete comparison** uses a 25-way softmax policy on the original 5 × 5 command grid. During exploration it mixes policy sampling with uniform draws. Evaluation chooses the most probable action. Targets, policy loss, boundary error and residual loss sum over all actions with policy weights. In particular $g=\mathbb E_\mu\sum_a p_\phi(a|s)R_1(s,a)^2$, so the gradient acts on the probabilities. This categorical variant omits Gaussian smoothing and uses the target categorical distribution. It changes the policy parameterization relative to deterministic TD3.

## 5. Multiplier and update order

Every `policy_delay` critic steps, compute the actor gradient using the current multiplier. From the same pre-update residual measurement, detach only the scalar used for dual ascent. Define

$$
z_k=\operatorname{clip}(g_k-\epsilon,-c,c),\quad
m_k=\rho m_{k-1}+(1-\rho)z_k,\quad
\lambda_{k+1}=\Pi_{[0,\lambda_{\max}]}(\lambda_k+\eta_\lambda w_k m_k).
$$

Initialize $m_0=z_0$. This is projected ascent with clipped, filtered violations. Setting $\rho=0$ removes smoothing. Negative gaps can decrease the multiplier, including from its upper bound. Direct projection avoids exponentiation. Nonfinite losses or gradient norms abort the affected optimizer step. Gradient norms are clipped before Adam.

$k$ counts completed actor updates. By default $w_k=1$. An optional linear schedule from `decay_start` to `decay_end` ends at `decay_floor`, scaling both the actor penalty and the dual step. A zero floor switches off both at the end. Critic physics losses continue. After each delayed step both target networks interpolate toward the online parameters with factor `polyak`.

## 中文核对要点

- 状态第 0 列是纵向速度，第 15 列是剩余时间。纵向项乘 $\dot v_x$，时间项单独取负号。角度统一用弧度。侧偏角的导数保留纵向加速度，航向误差扣除道路切线的旋转速度。
- 对状态求偏导时固定动作，对策略参数求导时保留动作到残差的两条路径。`tests/test_physics.py` 用解析函数检查符号、单位和混合导数，`tests/test_agent.py` 将实际策略的梯度增量与中心差分对照。
- 两个 Critic 各自拟合 TD、内部残差和边界条件。Actor 约束使用 Q1 的残差均方。乘子按有符号的约束差更新，投影到有限区间，默认不衰减。
- 连续时间方程约束局部模型的一致性。实际评估事件按控制时刻判断，安全到时比例由完整回合统计。Q 值和单图归一化值各自保留。
