# R92 · 局域格林函数与模型 DMFT

Python + NumPy 2.3.5。进入本目录运行

```sh
OPENBLAS_NUM_THREADS=1 python3 -B validate.py > replay.json
diff -u results.json replay.json
```

验证脚本会重写四个 CSV，内容是正 Matsubara 频率及负虚部，不能直接解读为实频谱。浮点末位随 BLAS 版本变化，验证以脚本中的容差为准。

## PW 接口边界

核对 Atomiverse-dev 的 7576ffccea446b221740c6263d060c04f781d8e1。硅样例来自 docs/tutorial/methods/pw-wannier.md 与 src/cpu/planewave/periodic_wannier.cpp，采用晶格常数 5.43 Å、四个金刚石键中心、2×2×2 Γ 网格。验证使用人工指定的跳跃、在位能和非均匀测试权重，无 SCF 数据，未作硅材料计算。

- include/atomiverse/cpu/planewave/periodic_wannier.h 的 PeriodicWannierResult 提供中心、展宽、总能和收敛信息。SCF 总能不能作为能带。
- src/cpu/planewave/periodic_wannier.cpp 的 compute 仅收集每个 k 的波函数用于局域化。include/atomiverse/cpu/electronic/wannier_localization.h 的 WannierLocalization 未返回优化后的 gauge。应在同一次 NSCF 中保留相同带顺序、相同相位的逐 k 本征值和最终 gauge，连同 k 点、权重、旋量约定和单位导出。单独重跑能带会引入相位及简并子空间的不确定性。
- wannier_h 将 Ry 转 eV 后作 U† diag(ε) U。local_matrix 在正交全空间求 Σ_k w_k [(iω+μ)I−H(k)−Σ]⁻¹ 和 Weiss 逆矩阵 G_loc⁻¹+Σ。对角自能取辅助能级极点形式，独立参考直接对角化 8×8 增广矩阵并投影，最大偏差 4.97×10⁻¹⁶ eV⁻¹。
- 真实关联材料还需要定义含部分占据能带的子空间、投影、相互作用和双计数、占据与化学势闭环。当前 PW 局域化限制于绝缘体占据态。矩阵接口与下述标量杂质求解分别测试，尚未构成材料计算链。

## 模型验证

1. 无自旋 Falicov–Kimball 模型。均匀半填充，局域静态占据 1/2，Hartree 项移入 μ。杂质解等权平均两个局域势 ±U/2 下的格林函数。以 Dyson 方程更新浴，混合 0.55，逐轮同时要求浴残差和 G_imp−G_loc 最大绝对值小于 10⁻¹³（分别为 eV、eV⁻¹）。半圆 DOS 的 t=1 eV，512 点第二类 Gauss–Chebyshev，β=16 eV⁻¹，64 个正频点。独立参考用 Δ=t²G 消元，求三次方程物理解。U=0、1、2、3 eV 分别用 39、45、75、69 轮。最大 G 偏差 6.19×10⁻¹⁴ eV⁻¹，浴偏差 1.57×10⁻¹³ eV，自能偏差 3.06×10⁻¹² eV。
2. Anderson 杂质解。单关联轨道、最多三个自旋简并浴轨道、实跃迁。对完整 Fock 空间作有限温度 Lehmann 求和。原子极限、无相互作用三浴轨道和低温两站点解析自能检查最大 G 误差 1.27×10⁻¹⁴ eV⁻¹。
3. 自旋 1/2 Hubbard 两站点近似。按 Potthoff, Phys. Rev. B 64, 165114 (2001) 的半填充条件 V²=t²Z 更新单浴轨道，迭代容差 10⁻⁹ eV²。β=160 eV⁻¹，用前三个正频对 Σ(iω)/(iω) 按 ω² 二次外推。t=1 eV，U=0 到 5 eV，1 至 51 轮，与该近似零温金属支解析式 Z=1−(U/6t)² 最大绝对偏差 2.21×10⁻⁹。该闭合只匹配低能矩，不逐频匹配浴。接近临界点须评估温度与频率外推，未验证绝缘支。
4. 负例覆盖非幺正规范、非厄米矩阵、非对称 DOS 和迭代预算不足，均按预期拒绝。
