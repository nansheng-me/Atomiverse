# R92 · Γ 点静态 TDA-BSE

在本目录运行以下命令。model.npz 是三轨道随机合成模型，供接口重放使用。真实输入就绪后把 model.npz 换成 ../si.npz 并更换输出前缀。

```sh
export OPENBLAS_NUM_THREADS=1
python3 -B test_bse.py -v
python3 -B bse.py model.npz --out model_ks
python3 -B ../gw/gw.py model.npz --out model_gw.json
python3 -B bse.py model.npz --qp model_gw.json --out model_qp
```

输入为实正交空间轨道的 eps[n]、化学家记号 eri[n,n,n,n]（Ha）及标量整数 nocc。先占据后空带，限闭壳层。默认对角采用 KS 跃迁能，传入 --qp 后采用对应轨道的准粒子能量差。可用同输入的 gw.py 线性化 JSON（须提供 vxc），或自行保证轨道顺序并传入 .npy 或含 qp 键的 .npz 数组（Ha）。屏蔽始终采用 KS 能量。

静态独立粒子极化按每个实轨道对 ia 计入自旋和正反跃迁，系数 −4/(εa−εi)。以 D 表示 KS 跃迁能对角阵、T 表示 ia 子空间，求 W=V−V[:,T](D/4+V[T,T])⁻¹V[T,:]。三重态矩阵元为对角跃迁能减 W(ij,ab)，单重态额外加 2V(ia,jb)。NPZ 记录完整矩阵、能量（Ha）和列本征向量，JSON 报告 eV、哈希与残差。5 项测试涵盖有序轨道对全空间 Dyson 逆、显式自旋矩阵、单跃迁解析解、剪刀算符、零耦合及非法输入。

Γ 点有限带截断，沿用输入的库仑零模约定。没有跃迁偶极、振子强度、k 网格或带数收敛验证。最低本征值未判明明暗，gap_minus_lowest_eV 仅为有限空间能量差，不可直接当作体相激子束缚能。非正本征值在 JSON 中计数，须检查参考态稳定性及截断误差。
