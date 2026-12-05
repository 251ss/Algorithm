# UC26WC1 赛题解读：LDPC Decoding Algorithm Based on QAIA

> 题面来源：<https://challenge.ucup.ac/p/UC26WC1?tid=6aed6de5dca641760998e9d7>（2026-11-28 读取，比赛进行中）
>
> 赛题组后来发布了规则补充与澄清公告，原文收在第一部分末尾的"赛题组公告"一节（2026-12-03 收录）。
>
> 文档分两部分。
>
> **第一部分是题面原文**，从题目页面逐字转写。正文是英文，公式直接取页面里的 LaTeX 源码，样例是页面上的原文。只动了格式：标题层级整体下调一级，页面上的相对链接改成绝对链接，独立公式用 `$$` 包起来，列表项内的换行用行尾两个空格表示。文字、数字、公式都没有改动。
>
> **第二部分是中文解读**，其中的题面公式取自页面原文；第 2.1 节整理赛题组的澄清：早先的统一答复（据参赛者转述）和上述公告，两者相悖时以公告为准。标注"实测"的内容来自对公开样例数据（`publish.in`、`publish.ans`、`publish_20261125.zip`）的计算，不是题面内容。
>
> 与页面原文有出入时，以页面为准。

## 第一部分　题面原文

### 页面信息

来自题目页面，不属于题面正文。

| 项目 | 内容 |
|---|---|
| 题目 | LDPC Decoding Algorithm Based on QAIA |
| 类型 | 传统题 |
| 时间限制 | 120000 ms |
| 内存限制 | 1024 MiB |
| 规则 | IOI |
| 状态 | 正在进行（已参加） |
| 结束时间 | 2026-12-8 20:00 |
| 持续时间 | 336 小时 |

以下为题面正文，逐字转写。

<!-- BEGIN_STATEMENT -->
#### 20261125 Updated: Download New Large Sample [publish_20261125.zip](https://challenge.ucup.ac/p/5/file/publish_20261125.zip?tid=6aed6de5dca641760998e9d7)

#### Download Large Sample [publish.in](https://challenge.ucup.ac/p/5/file/publish.in?tid=6aed6de5dca641760998e9d7) [publish.ans](https://challenge.ucup.ac/p/5/file/publish.ans?tid=6aed6de5dca641760998e9d7)

### Low-Density Parity-Check Decoding Algorithm Based on Quantum Annealing Inspired Algorithm

### Background

Low-Density Parity-Check (LDPC) code is an important channel error correction method, widely used in fields such as Wi-Fi, 5.5G communications, and optical communications. As communication rate keeps increasing, LDPC decoding throughput is soaring, and the demand for decoding performance keeps increasing. Traditional Belief Propagation (BP) – based decoding algorithms have reached a performance bottleneck. LDPC decoding algorithms based on quantum annealing processes demonstrate potential for improving throughput, and concepts in machine learning may enhance the behavior further. Therefore, this challenge invites participants to design an LDPC decoding algorithm that integrates the Quantum Annealing Inspired Algorithm (QAIA, for more introduction to QAIA, please see **appendix I**) and the Deep Unfolding (DU, for more details on Deep Unfolding, please see **reference [1]**) framework.

### Problem Statement

Given the parity-check matrix ${H}$ of a Low-Density Parity-Check (LDPC) code, along with the log-likelihood ratio (LLR) soft information $r_{i}$ for each bit, **you are required to design a decoding algorithm that recovers the original information bits.**

The decoding algorithm must be based on the parameter-update strategy of a Quantum Annealing Inspired Algorithm (QAIA), and embedded within a Deep Unfolding (DU) framework so that the hyperparameters during iteration become trainable. Here, QAIA serves as the core decoding algorithm itself, while DU is the training/parameterization framework — the two stand in a nested relationship, not as parallel alternatives.

**Your objective is to minimize the difference between the recovered bits and the original bits, where this difference is measured by the Bit Error Rate (BER). The number of iteration steps must not exceed 50 ($N_\text{steps} \leq 50$).**

1. **What is QAIA?**  
   QAIA is a class of iterative optimization algorithms inspired by the quantum annealing process. It formulates the decoding problem as an energy minimization problem: a set of state variables is defined, among which $x_i$ is the **target variable to be optimized** and $y_i$ is an **auxiliary variable**. During the iterative update, $x_i(t)$ evolves continuously and is finally discretized to either -1 or +1; through repeated iterations, the system energy decreases progressively until it approaches the optimal solution. The iterative update rule of QAIA is governed by several parameters. Taking the discrete Simulated Bifurcation (dSB) algorithm as an example, the key parameters include the time step $\Delta t$, the momentum coefficient $p(t)$, and the control parameter $\xi(t)$. Note that different QAIA variants (e.g., SimCIM, LQA) may require tuning different sets of hyperparameters. In traditional QAIA, these parameters are set to fixed values or determined empirically. This competition treats them as trainable hyperparameters, making them learnable through the Deep Unfolding framework, thereby achieving decoding performance superior to that of fixed parameters.
2. **Why combine with DU?** Traditional QAIA performs suboptimally for long code lengths, because its evolution equations are deterministic and it has very few tunable hyperparameters. This competition therefore encourages embedding QAIA's parameter-update strategy into the Deep Unfolding (DU) framework, making the hyperparameters trainable and thereby gaining more tunable degrees of freedom.
3. **Scope Limitation** Although other QAIA variants exist, this competition restricts QAIA to the following three specific algorithms and their variants (**see Appendix I for details**):

   - Simulated Bifurcation (SB) and its variants (e.g., discrete Simulated Bifurcation, dSB)
   - Simulated Coherent Ising Machine (SimCIM) and its variants
   - Local Quantum Annealing (LQA) and its variants

**You are free to design the cost function for LDPC decoding yourself.** Here is one idea for your reference (you may design your own). Following the idea presented in reference [2], We can transform the cost function of LDPC decoding into the following higher-order Ising model (for more details on traditional Ising model and higher-order Ising model, please see **Appendix III**):

$$
L(\sigma) = \sum_{i=1}^{N}-r_{i}\sigma_i + \frac{λ}{2}(M - \sum_{m=1}^{M} \prod_{n}^{N_m} \sigma_{I_{m,n}}) \tag{1}
$$

$\boldsymbol{\sigma_i :}$ $\sigma_i$ is the spin value corresponding to the decoding result of $i$-th bit. $\sigma_{i}$ can take values of -1 or +1, the relationship between code bits (take values of 0 or 1) and $\sigma_{i}$ is $CodeBit_{i} = (1 - \sigma_{i}) / 2$;

$\boldsymbol{r_i}:$ $r_i$ is the Log-Likelihood Ratio (LLR) soft-decision information of the $i$-th code bit, taken directly from the dataset (key `soft_information`). Sign convention: $r_i > 0$ favors bit 0 ($\sigma_i = +1$) and $r_i < 0$ favors bit 1 ($\sigma_i = -1$), while $|r_i|$ reflects the confidence. Only the sign and the relative magnitudes of $r_i$ matter: any positive rescaling of $r_i$ is equivalent to rescaling the learnable coefficient $\xi_i(t)$ in Eq. (6). The linear term of Eq. (1) and Eq. (4) is therefore written as $-r_i\sigma_i$. For reference, the LLR under the antipodal (BPSK-equivalent) convention of reference [1] reads $r_i^{(\text{ref})} = \frac{1-2\hat{x}_i}{2\sigma_0^{2}}$ with $\sigma_0^{2} = \frac{1}{2}10^{(-SNR_{dB}/10)}$, where $\hat{x}_i$ is the normalized received symbol; the positive factor $1/(2\sigma_0^{2})$ is absorbed by $\xi_i(t)$ and hence dropped. Note that the LLRs provided in the dataset are obtained by demapping the received symbols (16-QAM in the sample code), so the expression above serves as a convention reference rather than the exact generation formula.

$\boldsymbol{N:}$ $N$ is the number of code bits (i.e. code length), the code is the systematic code, and the first K bits are the information bits;

$\boldsymbol{K:}$ $K$ is the number of information bits (i.e. information length);

$\boldsymbol{R:}$ $R$ is the code rate of LDPC code, $R = K / N$;

$\boldsymbol{M:}$ $M$ is the number of the parity bits, $M = N - K$;

$\boldsymbol{H:}$ $H$ is parity check matrix with size $M \times N$;

$\boldsymbol{N_m:}$ $N_m$ is the number of non-zero elements in $m$-th row of the parity-check matrix;

$\boldsymbol{I_{m,n}:}$ $I_{m,n}$ is column index of the $n$-th non-zero element in the $m$-th row.

$\boldsymbol{\lambda:}$ $\lambda$ is a tunable hyper parameter.

This format of cost function in Eq. (1) can combine with QAIA directly. Take discrete Simulated Bifurcation (dSB, reference [2]) as an example, the cost function and evolution equation are:

$$
if|x_i|\leq1:
\begin{cases}
x_i(t+\Delta t) = x_i(t) + \dot{x_i}(t)\Delta t \\
y_i(t+\Delta t) = y_i(t) + \dot{y_i}(t)\Delta t
\end{cases}
$$

$$
else : \begin{cases}
x_i(t + \Delta t) = \text{sign}(x_i(t)) \\
y_i(t + \Delta t) = 0
\end{cases} \tag{2}
$$

where

$$
\begin{cases}
\dot{x_i}(t) = y_i(t) \\
\dot{y_i}(t) = -(\Delta - p(t))x_{i} - \left. \xi \frac{\partial L(x_i)}{\partial x_i} \right|_{x_i = \text{sign}(x_i)}
\end{cases} \tag{3}
$$

$\boldsymbol{\Delta:}$ $\Delta = 1$ , set as a constant;

$\boldsymbol{t:}$ $t$ is the evolution time, which is discretized to $N_{steps}$ according to the total evolution time $T$;

$\boldsymbol{\Delta t:}$ $\Delta t$ represents the step size for each evolution step;

$\boldsymbol{p(t):}$ $p(t) = t/T$ is a coefficient that varies uniformly from 0 to 1 over time as the iteration moves forward;

$\boldsymbol{\xi:}$ $\xi$ is a manually set hyperparameter, measures the relative scale between cost function term and bifurcation term;

$\boldsymbol{x_i:}$ $x_i$ is a continuous variable that evolves within the range $[-1, 1]$ . The state of $x_i$ after bifurcating to $\pm{1}$ corresponds to the optimized solution of cost function in Eq. (1): $\sigma_i = \text{sign}(x_i)$;

$\boldsymbol{y_i:}$ $y_i$ represents the generalized momentum corresponding to generalized position $x_{i}$;

$\boldsymbol{N_{\text{steps}}:}$ $N_{\text{steps}}$ is the number of iterations that updates $x_{i}$ and $y_{i}$. An iteration includes one step of Eq. (2) and (3). Here, $N_{\text{steps}} =  T / \Delta t$.

However, traditional QAIA approach exhibits suboptimal performance in the parameter regime characterized by long code lengths, and the modification is necessary. The difficulty lies in the fact that evolution equation is deterministic and few hyperparameters can be tuned. The following presents a straight-forward way that combines dSB algorithm and DU. First, the cost function is reformulated as follows:

$$
L(x) = \sum_{i=1}^{N} -r_{i}\ \text{sign}(x_i) + \sum_{m=1}^{M} \frac{\lambda_m(t)}{2} \left[1- \prod_{n}^{N_m} \text{sign}(x_{I_{m,n}}) \right] \tag{4}
$$

The evolution equation becomes:

$$
if |x_i|\leq 1: \begin{cases}
x_i(t + \Delta{t_i}) = x_i(t) + \dot{x_i}(t) \Delta{t_i} \\
y_i(t+ \Delta{t_i}) = y_i(t) + \dot{y_i}(t) \Delta{t_i}
\end{cases}
$$

$$
else: \begin{cases}
x_i(t+\Delta{t_i}) = \text{sign}(x_i(t)) \\
y_i(t + \Delta{t_i}) = 0
\end{cases} \tag{5}
$$

$$
\begin{cases}
\dot{x_i}(t) = y_i(t) \\
\dot{y_i}(t) = -(\Delta - p_i(t))x_i + \left. \xi_i(t) \frac{\partial{L}(x_i)}{\partial{x_i}} \right|_{x_i = \text{sign}(x_i)}
\end{cases} \tag{6}
$$

$\boldsymbol{\Delta{t_i}:}$ $\Delta{t_i}$ means the step size for each evolution step can change with evolution time $t$ and variable index $i$, which has the size $N_\text{steps} \times N$ and $\sum_t{\Delta{t_i}} = T$;

$\boldsymbol{p_i(t):}$ $p_i(t)$ can change with evolution time $t$ and variable index $i$, which has the size $N_\text{steps} \times N$. Note that it is not necessary to set $p_i(T)$ as 1 for DU optimization, $p_i(T)$ can be arbitrary positive value;

$\boldsymbol{\xi_{i}(t):}$ $\xi_{i}(t)$ can change with evolution time $t$ and variable index $i$, which has the size $N_\text{steps} \times N$;

$\boldsymbol{\lambda_{m}(t):}$ $\lambda_{m}(t)$ can change with parity check bits' index $m$ and evolution time $t$, which has the size $N_\text{steps} \times M$;

We define the cost function $C \left[\Delta t_i,p_i(t),\xi_{i}(t),\lambda_{m}(t) \right]$ as follows:

$$
C \left[\Delta t_{i},p_i(t),\xi_{i}(t),\lambda_{m}(t) \right] = \sum_{a=1}^{A} \lg BER_a \tag{7}
$$

This form is given for demonstration only. To ease backpropagation and training, participants may adopt other loss functions or design the cost function freely.

Here, $BER_a$ denotes the Bit Error Rate, i.e., the ratio of incorrectly received bits to the total number of information bits. The index $a$ ranges over the $A$ datasets, each characterized by a code length $N$ , a code rate $R$, a parity check matrix $H$ , and a signal-to-noise ratio (SNR). By computing the gradient of $C$ with respect to $\Delta t_{i}$,$p_i(t)$,$\xi_i(t)$,$\lambda_m(t)$, we can optimize these hyperparameters to minimize $C$ and thereby improve decoding performance.

Beyond the examples above, participants may also:

- modify the initial values $x_i(0)$ and $y_i(0)$;
- reduce the number of hyperparameters for faster convergence or increase the number of hyperparameters for better decoding behavior;
- introduce simple or empirical equations in the iteration or post-processing stage to improve performance;
- design the cost function freely.

These options are suggestions, not requirements; participants are free to develop alternative strategies.

**Decoding Model**

**input:** the parity-check matrix $H$ ($(N - K)\times N$, with 0/1 entries) and the LLR soft information $r_i$ for each bit.

**Optional input:** the generator matrix $G$ is also provided; contestants may also model the decoder based on $G$.

**Output:** the recovered code bits ($N$ values, each 0 or 1).

**Iteration constraint:** $N_{\text{steps}}\leq 50$ . One iteration step is defined as updating $x_{i}(t)$ and $y_{i}(t)$ once each, if $y_i(t)$ is not involved, one iteration step is defined as updating $x_i(t)$ once.

### Scoring

We need participants to combine QAIA and ideas of DU to develop an LDPC decoder that minimizes the difference between original bits and recovered bits. The score is calculated by following equation based on BER:

$$
Score = -\sum_{a=1}^{A} 10 \lg{\max(BER_a, 10^{-10})} \tag{8}
$$

$$
BER = \frac{\text{Number of incorrectly recovered information bits}}{\text{Number of information bits}} \tag{9}
$$

In Eq. (8), $a$ is the index of different dataset. The objective is to decrease BER within a fixed number of iteration layers ($N_{\text{steps}} \leq 50$). The final score is the sum from BERs under different data sets in Eq. (8). The higher the score, the better the LDPC decoding performance. The dataset used for evaluating algorithm performance is randomly generated under various SNRs. The challenge organizers will provide some public sample dataset, whereas the actual dataset used for scoring will not be publicly disclosed.

The dataset in Eq. (8) covers 12 combinations of LDPC code lengths $N$ and code rates $R$, specifically comprising all combinations of 4 code lengths (648, 1296, 1944, and 3888 bits) and three code rates (1/2, 2/3, 3/4). The trained hyperparameters must support these 12 cases. In the sample code, the parity-check matrix is row-regular: every row has 7 non-zero entries, while the columns are not necessarily equal to each other, so the matrix is not fully regular. For three code rates presented above, the corresponding $8.0$ dB $\geq$ SNRs $\geq 5.5$ dB when $R = 1/2$ , $11.0$ dB $\geq$ SNR $\geq 8.5$ dB when $R = 2/3$ , and $12.5$ dB $\geq$ SNR $\geq 10.0$ dB when $R = 3/4$.

### Input

The first line contains four numbers $N$, $K$, $B$, and $SNR$, where $N$, $K$, and $B$ are integers representing the code bit length, the information bit length, and the batch size (default=500), respectively, and $SNR$ is a floating-point number representing the signal-to-noise ratio (in dB).

The next $N - K$ lines each contain $N$ integers (0 or 1), representing the parity-check matrix $H$.

The next $B$ lines each contain $N$ floating-point numbers, representing the LLR soft information $r_i$ for each bit.

The next $K$ lines each contain $N$ integers (0 or 1), representing the generator matrix $G$.

### Output

The output consists of $B$ lines, each containing $N$ integers (0 or 1), representing the decoded bits.

### Sample

### 输入数据 1

```
14 7 1 6.0
0 1 1 1 1 1 1 1 0 0 0 0 0 0
1 0 1 1 1 1 1 0 1 0 0 0 0 0
1 1 0 1 1 1 1 0 0 1 0 0 0 0
1 1 1 0 1 1 1 0 0 0 1 0 0 0
1 1 1 1 0 1 1 0 0 0 0 1 0 0
1 1 1 1 1 0 1 0 0 0 0 0 1 0
1 1 1 1 1 1 0 0 0 0 0 0 0 1
-1.0 -1.0 -1.0 -1.0 -1.0 -1.0 -1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0
1 0 0 0 0 0 0 0 1 1 1 1 1 1
0 1 0 0 0 0 0 1 0 1 1 1 1 1
0 0 1 0 0 0 0 1 1 0 1 1 1 1
0 0 0 1 0 0 0 1 1 1 0 1 1 1
0 0 0 0 1 0 0 1 1 1 1 0 1 1
0 0 0 0 0 1 0 1 1 1 1 1 0 1
0 0 0 0 0 0 1 1 1 1 1 1 1 0
```

### 输出数据 1

```
1 1 1 1 1 1 1 0 0 0 0 0 0 0
```

Large Sample Data Download [publish.in](https://challenge.ucup.ac/p/5/file/publish.in?tid=6aed6de5dca641760998e9d7) [publish.ans](https://challenge.ucup.ac/p/5/file/publish.ans?tid=6aed6de5dca641760998e9d7)

Large Sample Data (20261125 updated) Download [publish_20261125.zip](https://challenge.ucup.ac/p/5/file/publish_20261125.zip?tid=6aed6de5dca641760998e9d7)

### Requirements

1. Participants must use QAIA as the sole decoding framework, restricted to Simulated Bifurcation (SB, including its discrete variant dSB), Simulated Coherent Ising Machine (SimCIM), and Local Quantum Annealing (LQA), together with their variants. Submissions using any other algorithm as the primary decoder (e.g., belief propagation, min-sum, bit-flip) are invalid and scored zero. Post-processing the QAIA output with belief propagation, bit-flip, or their derivatives (e.g., MinSum, Normalized MinSum) is strictly prohibited.
2. The number of iteration steps in QAIA must satisfy $N_{\text{steps}} \leq \ 50$, one iteration step means updating $x_i(t)$ and $y_i(t)$ once, If participants adopt a method of batch-generating random initial guesses x_i (t) and y_i (t), and updating them for an LDPC code, a maximum of 6 sets of initial guesses shall be generated per LDPC code. If the update tasks submitted by participants cannot be executed in parallel, the total number of iterations will be calculated cumulatively. For instance, if a participant first performs 50 iterations using the bSB algorithm in Module A, and then performs another 50 iterations using the LQA algorithm in Module B with the output of Module A as the input, the total number of iterations will be 50 + 50 = 100.
3. The optimized parameter selection or the designed parameter update mechanism should be generalizable, ensuring that the proposed scheme is robust across randomly generated datasets. Note that different optimized parameters can be saved independently under different code length $N$;
4. No information from ground-truth original bits can be used in the LDPC decoding algorithm;
5. The total size of all files submitted by the participant must be less than 512 KB;
6. The code submitted by participants must run within 2 minutes per case on the platform.
7. A public sample dataset provided by the organizers (see attachment).

### Reference:

[1] [https://doi.org/10.1103/PhysRevResearch.6.043325](https://doi.org/10.1103/PhysRevResearch.6.043325);

[2] [https://ieeexplore.ieee.org/abstract/document/9366137](https://ieeexplore.ieee.org/abstract/document/9366137);

[3] [https://doi.org/10.1126/sciadv.abe7953](https://doi.org/10.1126/sciadv.abe7953).

### Appendix I: Quantum Annealing Inspired Algorithms

Quantum annealing inspired algorithms (QAIA) are classical algorithms that simulate the behaviors of quantum mechanics or specialized physical hardware classically on conventional computers. By utilizing phenomena like quantum tunneling, bifurcation, and continuous spin evolution, these algorithms solve NP-hard combinatorial problems with massive speed and high parallelism. We shall briefly introduce QAIA related to this challenge, You may refer to the code implementation at [https://atomgit.com/mindspore/mindquantum/tree/master/mindquantum/algorithm/qaia](https://atomgit.com/mindspore/mindquantum/tree/master/mindquantum/algorithm/qaia);

1. Simulated Bifurcation (SB): The Simulated Bifurcation algorithm is a fast, highly parallelizable combinatorial optimization method. It is inspired by the physical principles of non-linear resonant systems, specifically adiabatic bifurcation dynamics. SB converts discrete binary variables into continuous positions and momenta, embedding the optimization problem into classical Hamiltonian equations of motion. The algorithm starts with all particles in a stable, single-well potential. As time evolves, the system parameters change, forcing a 'bifurcation' where the single stable state splits into multiple distinct energy wells. The particles are naturally driven into these split states, which correspond to the local minima of the target problem. For more information on SB algorithm and its variants, you can see references: [https://doi.org/10.1126/sciadv.abe7953](https://doi.org/10.1126/sciadv.abe7953), [https://doi.org/10.1038/srep21686](https://doi.org/10.1038/srep21686);
2. Simulated Coherent Ising Machine (SimCIM): SimCIM is a classical simulation algorithm that models the physical behavior of a Coherent Ising Machine (CIM). A physical CIM uses optical parametric oscillators (OPOs) in fiber loops where spins are represented by the phase amplitudes of light pulses. SimCIM captures this optical system using stochastic differential equations. It handles each spin as a continuous variable bounded within the range [-1,1]. During the iterative process, it simulates the interference, parametric amplification, linear loss, and noise inherent to the optical pulses. As the parametric gain increases over time, the continuous amplitudes are driven toward the boundaries, effectively settling the spins into a low-energy configuration. For more information on SimCIM algorithm and its variants, you can see references: [https://doi.org/10.1364/OE.27.010288](https://doi.org/10.1364/OE.27.010288); [https://doi.org/10.1002/qute.202100077](https://doi.org/10.1002/qute.202100077).
3. Local Quantum Annealing (LQA): Local Quantum Annealing is quantum-inspired algorithm developed under the inspiration of Quantum Annealing. Its core idea is to utilize classical gradient-based optimization algorithms to simulate the process of quantum annealing. The term 'local' signifies that, unlike traditional quantum annealing, which globally updates a quantum state composed of multiple qubits via the Hamiltonian and the Schrödinger equation, the LQA method can rapidly update different quantum states individually based on gradients. For more information on LQA algorithm and its variants, you can see reference: [https://doi.org/10.1103/PhysRevApplied.18.034016](https://doi.org/10.1103/PhysRevApplied.18.034016).

### Appendix II: General Process of Wireless Communication

The following is the information flow in a typical wireless transmission process. We need participants to focus on step (6).

1. Source Coding: The process begins with raw data (such as text). The source encoder compresses the raw data to remove redundancy, outputting a clean, information-dense information bitstream (0-1 bits, which is randomly generated).
2. LDPC Encoding: The information bits from step (1) are passed to the LDPC encoder. By utilizing a parity-check matrix H, the encoder calculates and appends redundant parity check bits to the information bits. This creates a longer, error-resilient block of bits called a codeword.
3. Modulation: The binary codeword can't be transmitted directly into the air. A modulator maps groups of bits onto analog symbols (We use 16-QAM). These symbols are shifted to high frequencies and transmitted as electromagnetic waves;
4. Channel Transmission (Noise Addition): As the electromagnetic signal travels through the physical channel, the environment injects thermal noise (We use Additive White Gaussian Noise, AWGN) and causes attenuation, which distorts the clean analog waveforms.
5. Demodulation & LLR Generation: The receiver's demodulator captures the distorted analog waveform. Instead of making an immediate 'hard' guess on whether each bit is a 0 or a 1, it performs a 'soft' evaluation. It measures the voltage or phase distance of the received symbol from the ideal constellation points and calculates a Log-Likelihood Ratio (LLR) for each bit. These LLR values represent the 'soft information', where the sign indicates the most likely bit value and the magnitude indicates the confidence level.
6. **LDPC Decoding (the module that participants need to develop):** These LLR values in step (5) are fed into the LDPC decoder. The LDPC decoder will return recovered information bits.
7. Source Decoding: After obtaining the recovered bits, the parity bits are discarded, and the source decoder decompresses this error-free bitstream back into its original format for the user.

### Appendix III: Traditional Ising model and Higher-Order Ising Model

The Ising model is originally developed to understand ferromagnetism in physics, it has evolved into a foundational mathematical tool in computer science and machine learning for solving complex combinatorial optimization problems. The traditional Ising model consists of discrete variables called spins, which can be in one of two states: up (+1) or down (-1). The model evaluates the total energy (i.e. cost function) of a system based on individual spin configurations $\sigma_i \in\{-1, 1\}$,external magnetic fields $h_i$,and pairwise interactions between spins $J_{ij}$. The mathematical expression for the traditional Ising model is (for simplicity, we omit negative signs and index constraints.):

$$
H(\sigma) = \sum_i h_i\sigma_i + \sum_{ij}J_{ij}\sigma_i \sigma_j \tag{A1}
$$

The model represents a quadratic polynomial of spin variables $\sigma$ , which can be mapped directly onto standard Quadratic Unconstrained Binary Optimization (QUBO) problems using the transformation $s_i = (1-\sigma_i) / 2 $. While the traditional model is restricted to pairwise interactions, many complex real-world optimization landscapes involve simultaneous dependencies among multiple variables. The higher-order Ising Model expands the framework by incorporating multi-body interactions into the polynomial structure. The mathematical expression for the higher-order Ising model is

$$
H(\sigma) = \sum_{i} h_i\sigma_i + \sum_{ij} J_{ij}\sigma_i \sigma_j + \sum_{ijk} K_{ijk} \sigma_i \sigma_j \sigma_k + \sum_{ijkl}L_{ijkl} \sigma_i \sigma_j \sigma_k \sigma_l + ... \tag{A2}
$$

$K_{ijk}$ and $L_{ijkl}$ are third and fourth order coefficient respectively. The higher-order Ising model maps directly to Higher-order Unconstrained Binary Optimization (HUBO) via the transformation $s_i = (1-\sigma_i) / 2 $.
<!-- END_STATEMENT -->

### 赛题组公告：规则补充与澄清

来自赛题组公告，不属于题面正文（2026-12-03 收录）。以下逐字转写，只调整了段落，文字、数字、公式都没有改动。

<!-- BEGIN_NOTICE -->
对于本题目中题面描述有疏漏或不清晰，而导致选手对题意理解模糊，或者提交代码不合规则，我们在此深表歉意。

以下是对于原题目规则的补充，以及一些限制的澄清，如果之前对于部分选手的回复与以下规则相悖，请以以下规则为准；如果被取消成绩的某些选手代码符合以下规则，请重新提交，后续检查将会以以下规则为准。如有其他疑问，可继续在提问区提出。

1、关于轨迹数量及其之间规则的澄清：

根据对评论区选手问题的综合理解，题目描述中“每个LDPC码最多生成6组初始猜测（a maximum of 6 sets of initial guesses shall be generated per LDPC code）”及初始猜测的迭代过程，与选手提问中的“轨迹”含义对应。在此，对于之前公告中的“轨迹”的描述，进一步澄清如下：

一条“轨迹”可理解为：对描述LDPC码字的初始猜测（即初始待优化变量）进行优化更新，得到最后输出结果的过程。允许的轨迹总数<=6条，且需要满足如下独立性要求：

（1）在任意一条轨迹迭代演化期间，轨迹之间“严禁任何形式的数据交换、耦合或信息共享”，即任意一条轨迹优化的过程中不能利用其他轨迹的信息作为输入（如均值吸引/排斥、跨轨均值校验力、跨轨方差调噪、固定步交换状态、共识锁位或串行排斥前轨终态等）；

（2）多条轨迹必须使用完全相同的更新公式与超参数表，仅允许初态与每步输入的随机数不同。

以上规则是基于此前对题面描述不够严谨，而对题目进行的进一步阐释和明确，并未增加额外的题面要求，对应题目描述中的“a maximum of 6 sets of initial guesses shall be generated per LDPC code”。

2、关于单条轨迹中迭代步数<=50步的澄清：

本赛题定义的“一步迭代”指更新一次待优化参数（即输出变量），在单步迭代中，仅限制选手不能重复使用相同公式进行更新（即一步迭代中每一个公式只能使用一次），除此以外对单步迭代中的中间变量数目和公式形式不做限制。不过需要注意，代码的运行时间依然要在赛题允许的范围内。另外，一步迭代的过程中可以选择更新全部或者部分参数，但是一旦更新一部分参数之后，下一次更新将被算作第二步迭代。

3、关于QAIA算法和BP算法的边界定义

更新自旋对应的变量{x_i}时，作用力或梯度必须是比特状态或者{x_i}的函数。迭代主体公式中如果使用BP算法、Min-Sum算法（包括连续变量写成的BP等）则会被认为违反Requirement 1，如下3种情况会被认定为使用BP/Min-Sum算法，进而可能被取消参赛提交：

(1) 某次迭代中的状态含独立的每边变量（自旋在其所属每个校验处各有一份副本），且更新是对校验内其他成员的 tanh/atanh 乘积；

(2) 更新迭代的最终不动点与 Bethe 自由能驻点重合；

(3) 其他公开文献中描述的标准BP/Min-Sum算法；

除此之外，更新公式可以非线性（如自旋乘积的饱和函数），代价函数可自由设计。

4、关于后处理的限制

（1）后处理方法同样不能使用BP、Min-Sum或者bit-flip，关于BP/Min-Sum的判断可以参考第3条；

（2）后处理不能使用迭代方法，只能对最终输出变量更新一次（不计入之前的50次迭代），其他不做限制。
<!-- END_NOTICE -->

## 第二部分　中文解读

### 1. 题目在做什么

给出一个 LDPC 码的校验矩阵 $H$，以及接收端算出的每个比特的对数似然比（LLR）$r_i$，要求恢复原始信息比特，使误比特率（BER）尽量低。对应原文的 Background、Problem Statement、Decoding Model 三节。

译码器用哪种算法有明确规定：

- 译码算法必须基于量子退火启发算法（QAIA）的参数更新策略，并嵌入深度展开（DU）框架，让迭代中的超参数可以训练。题面的说法是：QAIA 是译码算法本身，DU 是训练和参数化框架，两者是嵌套关系，不是并列的两个选项。
- QAIA 只允许三种算法及其变体：模拟分叉（SB，含离散变体 dSB）、模拟相干伊辛机（SimCIM）、局部量子退火（LQA）。
- 迭代步数 $N_\text{steps} \leq 50$，按每条轨迹计。

### 2. 硬性要求

以下按题面 Requirements 的原编号整理。R1、R2 的计数和判定边界同时纳入赛题组的澄清：早先的统一答复（据参赛者转述），以及规则补充与澄清公告（原文见第一部分的"赛题组公告"一节）。两者相悖时以公告为准。第一部分的英文题面保留原文。

1. **R1：QAIA 必须是唯一的译码框架。** 限 SB（含 dSB）、SimCIM、LQA 及其变体。不得用 BP、min-sum、比特翻转等作主译码器，也不得用 BP、比特翻转或其衍生算法对 QAIA 输出做后处理。后处理还不能用迭代方法，只能对最终输出变量更新一次。
2. **R2：每个码字最多 6 条轨迹，每条轨迹最多 50 步。** 两项是独立的硬上限，少用步数不能换取第 7 条轨迹。轨迹之间不能交换信息，各轨迹的更新公式与超参数表必须相同。具体计数见下方澄清。
3. **R3：参数要有泛化性。** 参数或参数更新机制要能推广到随机生成的数据集；不同码长 $N$ 可以分别保存参数。
4. **R4：推理不能使用真值。** 译码算法不能使用原始比特（真实答案）的信息。
5. **R5：所有提交文件合计小于 512 KB。**
6. **R6：每个测试点须在 2 分钟内跑完。**
7. **R7：赛题组提供公开样例数据。** 见题面附件。

#### 2.1 赛题组澄清：轨迹、步数、BP 边界与后处理如何判定

本节依据两份材料：早先的统一答复（据参赛者转述），以及规则补充与澄清公告（原文见第一部分的"赛题组公告"一节）。公告写明：此前的回复如与公告相悖，以公告为准；后续检查也以公告为准。下面按公告的四条整理，早先答复中仍然有效的计数边界一并写入。

**判的不只是输出。** 每批输出 $B\times N$ 个比特，BER 只统计每帧前 $K$ 位，但低 BER 不能抵消违规。R1 或 R2 任一不满足，提交即无效。赛题组依据提交的**代码和报告**检查实际更新机制；改名或改写代码结构不改变判定。边界不确定时，应在提交前向赛题组说明实际状态变量、更新公式及每帧轨迹和步数，而不是只报算法名称；公告也指出有疑问可在提问区提出。

**轨迹：每个码字最多 6 条，彼此独立。** 公告把"轨迹"定义为：对描述 LDPC 码字的初始猜测（即初始待优化变量）进行优化更新、得到最后输出结果的过程。题面说的"每个 LDPC 码最多生成 6 组初始猜测"对应"轨迹总数 ≤ 6 条"。独立性有两项要求：

- 迭代演化期间，轨迹之间严禁任何形式的数据交换、耦合或信息共享，任何一条轨迹都不能把其他轨迹的信息作为输入。公告点名的例子有：均值吸引/排斥、跨轨均值校验力、跨轨方差调噪、固定步交换状态、共识锁位、串行排斥前轨终态。
- 多条轨迹必须使用完全相同的更新公式与超参数表，只有初态和每步输入的随机数可以不同。

早先答复中的计数边界，公告没有改动：6 数的是每个码字在整个译码过程中生成的初始猜测总数，不是同时运行的轨迹数；随机或确定性、开始时或中途生成、并行或串行，均计入。允许用校验或似然检测失败，并据此在已有的至多 6 个候选中择优，择优发生在迭代结束之后，属于后处理；不能用失败触发额外轨迹。以下均不允许：先跑 6 条，失败后为该帧补跑；扰动已有状态后重启，或从同一状态改用另一代价函数重启，把它当成原轨迹的延续；保留 6 条中最好的一条，再从它派生 6 条。公告说明这些要求是对题面的进一步阐释和明确，没有增加额外的题面要求。

**步数：每条轨迹最多 50 步，只更新一部分参数也算一步。** 公告定义的"一步迭代"是更新一次待优化参数（即输出变量）。一步之内，只限制不能重复使用相同公式进行更新，即一步中每个公式只能用一次；中间变量的数目和公式形式不受限制，运行时间仍须在赛题允许的范围内。一步可以更新全部参数，也可以只更新一部分；一旦更新了一部分参数，下一次更新就算第二步。按字面理解，同一轮里先更新一批节点、再更新另一批节点是两步，不存在"半步"。

早先答复中的计数边界，公告没有改动：50 数的是串行依赖链上的更新步数；可独立并行的副本各有最多 50 步；若后一阶段以上一阶段的输出为输入，则共用 50 步，例如 A 做 50 步、B 接着做 50 步，合计 100 步，超限。需要改变搜索方式时，可缩短轨迹、把确定性扰动写进同一条轨迹的更新律，或改进代价函数；这些做法都不放宽 6 和 50 的上限。

**与 BP 的边界。** 更新自旋对应的变量 $\{x_i\}$ 时，作用力或梯度必须是比特状态或 $\{x_i\}$ 的函数。迭代主体公式中如果使用 BP、Min-Sum 算法（包括用连续变量写成的 BP 等），即违反 R1。公告列出三种会被认定为使用 BP/Min-Sum 的情况，进而可能被取消参赛提交：

- 某次迭代中的状态含独立的每边变量（自旋在其所属每个校验处各有一份副本），且更新是对校验内其他成员的 tanh/atanh 乘积；
- 更新迭代的最终不动点与 Bethe 自由能驻点重合；
- 其他公开文献中描述的标准 BP/Min-Sum 算法。

这三种情况在公告里并列列出，没有要求同时满足；早先的转述把前两种写成了需要同时成立，以公告为准。除上述情况外，更新公式可以是非线性的（如自旋乘积的饱和函数），代价函数可自由设计。所以单看公式里出现乘积或饱和函数，不能判为 BP。

**后处理。** 后处理同样不能使用 BP、Min-Sum 或 bit-flip，判断方式同上一条。后处理不能用迭代方法，只能对最终输出变量更新一次；这一次不计入前面的 50 次迭代。除此以外不做限制。

另外，比赛信息来自页面侧栏和 Universal Cup 官网公告，不在题面正文里：比赛名是 The 2026 UCup Winter Online Challenge sponsored by Huawei，截止 2026-12-8 20:00（UTC+8），赛制为 IOI。

### 3. 评分

对应原文的 Scoring 一节。

$$
Score = -\sum_{a=1}^{A} 10 \lg{\max(BER_a, 10^{-10})} \tag{8}
$$

$$
BER = \frac{\text{Number of incorrectly recovered information bits}}{\text{Number of information bits}} \tag{9}
$$

- $a$ 是数据集编号。每个数据集由码长 $N$、码率 $R$、校验矩阵 $H$ 和信噪比（SNR）决定。
- **只统计信息比特**，也就是码字的前 $K$ 位。校验位出错不计入 BER。
- 每个数据集的得分是 $-10\lg(BER_a)$，BER 每降低 10 倍多得 10 分。BER 为 0 时按 $10^{-10}$ 计，得 100 分。
- 最终分数是所有数据集得分之和，越高越好。

| BER | 10% | 1% | 0.1% | 0.01% | $10^{-5}$ | $10^{-9}$ | 0 |
|---|---|---|---|---|---|---|---|
| 该数据集得分 | 10 | 20 | 30 | 40 | 50 | 90 | 100 |

数据集的范围：

- 覆盖 12 种组合：4 种码长（648、1296、1944、3888）乘 3 种码率（1/2、2/3、3/4）。训练出的超参数必须支持这 12 种情况。
- SNR 范围随码率变化：$R = 1/2$ 时 5.5 到 8.0 dB，$R = 2/3$ 时 8.5 到 11.0 dB，$R = 3/4$ 时 10.0 到 12.5 dB。
- 评分用的数据集随机生成，不公开。主办方只提供公开样例。

### 4. 输入与输出

对应原文的 Input、Output 两节。

| 位置 | 行数 | 内容 |
|---|---|---|
| 第 1 行 | 1 | `N K B SNR` |
| 接下来 | $N - K$ | 每行 $N$ 个 0/1，校验矩阵 $H$ |
| 接下来 | $B$ | 每行 $N$ 个浮点数，LLR 软信息 $r_i$ |
| 最后 | $K$ | 每行 $N$ 个 0/1，生成矩阵 $G$ |

- $N$：码长。$K$：信息位长度。$B$：批大小，默认 500。`SNR`：信噪比，单位 dB。
- 码是系统码，前 $K$ 位是信息位。
- 生成矩阵 $G$ 是可选输入，参赛者也可以基于 $G$ 建模。
- **输出**：$B$ 行，每行 $N$ 个 0/1，是译码出的完整码字。**输出 $N$ 个比特，不是只输出 $K$ 个信息位。**

实测补充的结构。以下性质在 37 组数据（36 组测试点加发布数据）上全部成立：

- 记 $H$ 的前 $K$ 列为 $P$，则 $H = [\,P \mid I\,]$，$G = [\,I \mid P^{T}\,]$，即系统码。校验位部分是单位矩阵。
- 每个校验位只出现在一个校验方程里，等于该行各信息位的异或。
- LLR 的符号：大于 0 倾向比特 0，小于 0 倾向比特 1，绝对值表示置信度。这一点与题面的符号约定一致。

### 5. 样例说明

样例是 $N=14$，$K=7$，$B=1$，SNR = 6.0，原文见第一部分的 Sample 一节。

- $H$ 的前 7 列是"对角线为 0、其余为 1"的矩阵，后 7 列是单位矩阵。$G$ 的前 7 列是单位矩阵，后 7 列是同一个矩阵。也就是第 4 节说的 $H = [\,P \mid I\,]$、$G = [\,I \mid P^{T}\,]$。
- LLR 的前 7 位是 $-1.0$，后 7 位是 $1.0$。按符号判决，信息位全是 1，校验位全是 0。
- 每个校验方程包含 6 个信息位和 1 个校验位，6 个 1 异或得 0，与校验位一致，所以这个判决结果满足全部校验方程，输出就是它。

### 6. 方法框架：QAIA 加深度展开

对应原文 Problem Statement 的后半部分，从代价函数到"These options are suggestions, not requirements"。

#### 6.1 QAIA 是什么

题面的解释：QAIA 是一类受量子退火过程启发的迭代优化算法。它把译码问题写成能量最小化问题，定义一组状态变量，其中 $x_i$ 是待优化的目标变量，$y_i$ 是辅助变量。迭代更新时 $x_i(t)$ 连续演化，最后离散化成 $-1$ 或 $+1$；反复迭代，系统能量逐步下降，直到接近最优解。

更新规则由若干参数控制。以 dSB 为例，关键参数是时间步长 $\Delta t$、动量系数 $p(t)$ 和控制参数 $\xi(t)$。SimCIM、LQA 等变体要调的超参数各不相同。传统做法里这些参数取固定值或凭经验确定，本比赛把它们当作可训练的超参数。

传统 QAIA 在长码长下表现不好，原因是演化方程是确定性的，可调的超参数很少。深度展开的作用就是把这些超参数变成可训练的。

#### 6.2 符号

| 符号 | 含义 |
|---|---|
| $\sigma_i$ | 第 $i$ 个比特的译码结果对应的自旋，取 $-1$ 或 $+1$。$CodeBit_{i} = (1 - \sigma_{i}) / 2$ |
| $r_i$ | 第 $i$ 个码比特的 LLR 软信息，直接取自数据集 |
| $N$ | 码比特数（码长） |
| $K$ | 信息比特数 |
| $R$ | 码率，$R = K / N$ |
| $M$ | 校验比特数，$M = N - K$ |
| $H$ | 校验矩阵，大小 $M \times N$ |
| $N_m$ | $H$ 第 $m$ 行的非零元素个数 |
| $I_{m,n}$ | $H$ 第 $m$ 行第 $n$ 个非零元素的列索引 |
| $\lambda$ | 可调超参数 |

#### 6.3 参考代价函数（式 1）

题面说明代价函数可以自己设计，下面只是一个参考写法，思路来自参考文献 [2]，形式是高阶 Ising 模型：

$$
L(\sigma) = \sum_{i=1}^{N}-r_{i}\sigma_i + \frac{λ}{2}(M - \sum_{m=1}^{M} \prod_{n}^{N_m} \sigma_{I_{m,n}}) \tag{1}
$$

两项的含义：

- 第一项是信道项。$r_i > 0$ 时 $\sigma_i = +1$（比特 0）使能量更低，$r_i < 0$ 时 $\sigma_i = -1$（比特 1）使能量更低。
- 第二项是校验项。某个校验方程满足时，该行自旋的乘积是 $+1$，贡献 0；不满足时乘积是 $-1$，贡献 2。乘上 $\lambda/2$ 之后，第二项等于 $\lambda$ 乘以不满足的校验方程个数。

关于 $r_i$ 的尺度，题面说明只有符号和相对大小重要：$r_i$ 整体乘一个正数，等价于缩放式 (6) 里的可学习系数 $\xi_i(t)$。

题面还给了一个参考公式：参考文献 [1] 的 BPSK 约定下，$r_i^{(\text{ref})} = \frac{1-2\hat{x}_i}{2\sigma_0^{2}}$，其中 $\sigma_0^{2} = \frac{1}{2}10^{(-SNR_{dB}/10)}$，$\hat{x}_i$ 是归一化的接收符号。但题面明确说，数据集中的 LLR 是对接收符号解映射得到的（样例代码里是 16-QAM），这个公式只是约定参考，不是实际的生成公式。

#### 6.4 dSB 的演化方程（式 2、式 3）

式 (1) 这种形式的代价函数可以直接和 QAIA 结合。以 dSB 为例，每一步先判断 $x_i$ 是否超出范围 $[-1, 1]$：在范围内时，$x_i$ 和 $y_i$ 按式 (3) 的导数做一步欧拉更新；超出范围时，$x_i$ 固定为 $\text{sign}(x_i(t))$，$y_i$ 置 0。导数的定义是

$$
\begin{cases}
\dot{x_i}(t) = y_i(t) \\
\dot{y_i}(t) = -(\Delta - p(t))x_{i} - \left. \xi \frac{\partial L(x_i)}{\partial x_i} \right|_{x_i = \text{sign}(x_i)}
\end{cases} \tag{3}
$$

完整的式 (2) 和式 (3) 见第一部分。

| 符号 | 含义 |
|---|---|
| $\Delta$ | 常数 1 |
| $t$ | 演化时间，按总演化时间 $T$ 离散成 $N_\text{steps}$ 步 |
| $\Delta t$ | 每个演化步的步长 |
| $p(t)$ | $t/T$，随迭代从 0 均匀变到 1 |
| $\xi$ | 人工设定的超参数，衡量代价函数项与分叉项的相对尺度 |
| $x_i$ | 在 $[-1, 1]$ 内演化的连续变量。分叉到 $\pm 1$ 后，$\sigma_i = \text{sign}(x_i)$ 就是译码结果 |
| $y_i$ | 对应于 $x_i$ 的广义动量 |
| $N_\text{steps}$ | 更新 $x_i$ 和 $y_i$ 的迭代次数。一次迭代包括式 (2) 和式 (3) 各一步，$N_{\text{steps}} =  T / \Delta t$ |

#### 6.5 和深度展开结合的写法（式 4 到式 7）

题面给了一种把 dSB 和深度展开结合的直接做法：把固定参数换成可训练的参数。代价函数先改写成

$$
L(x) = \sum_{i=1}^{N} -r_{i}\ \text{sign}(x_i) + \sum_{m=1}^{M} \frac{\lambda_m(t)}{2} \left[1- \prod_{n}^{N_m} \text{sign}(x_{I_{m,n}}) \right] \tag{4}
$$

演化方程的形式不变，只是步长换成 $\Delta{t_i}$（式 5），导数项变成

$$
\begin{cases}
\dot{x_i}(t) = y_i(t) \\
\dot{y_i}(t) = -(\Delta - p_i(t))x_i + \left. \xi_i(t) \frac{\partial{L}(x_i)}{\partial{x_i}} \right|_{x_i = \text{sign}(x_i)}
\end{cases} \tag{6}
$$

可训练的参数及其尺寸：

| 参数 | 含义 | 尺寸 |
|---|---|---|
| $\Delta{t_i}$ | 步长，随演化时间 $t$ 和变量编号 $i$ 变化，$\sum_t{\Delta{t_i}} = T$ | $N_\text{steps} \times N$ |
| $p_i(t)$ | 随 $t$ 和 $i$ 变化。$p_i(T)$ 不必等于 1，可以是任意正数 | $N_\text{steps} \times N$ |
| $\xi_{i}(t)$ | 随 $t$ 和 $i$ 变化 | $N_\text{steps} \times N$ |
| $\lambda_{m}(t)$ | 随校验方程编号 $m$ 和 $t$ 变化 | $N_\text{steps} \times M$ |

训练目标是让下面的 $C$ 最小：

$$
C \left[\Delta t_{i},p_i(t),\xi_{i}(t),\lambda_{m}(t) \right] = \sum_{a=1}^{A} \lg BER_a \tag{7}
$$

$BER_a$ 是第 $a$ 个数据集上的误比特率，即恢复错误的信息比特数除以信息比特总数。对 $C$ 求梯度来更新这些超参数。

题面强调这个形式只是演示。为了便于反向传播和训练，可以换别的损失函数，也可以自由设计代价函数。

注意：式 (3) 里 $\xi$ 这一项前面是负号，式 (6) 里 $\xi_i(t)$ 这一项前面是正号。题面原文如此。

#### 6.6 题面列出的可选做法

- 修改初值 $x_i(0)$ 和 $y_i(0)$。
- 减少超参数数量以加快收敛，或增加超参数数量以改善译码表现。
- 在迭代阶段或后处理阶段引入简单的或经验性的方程来提升性能。
- 自由设计代价函数。

题面的说明是：这些是建议，不是要求，可以另想办法。可选做法仍受 R1、R2 约束，尤其不能用修改初值或代价函数来重启轨迹；后处理阶段的方程不能迭代，只能对最终输出变量更新一次。见第 2.1 节。

### 7. 附录与参考文献要点

#### 7.1 附录 I：QAIA 简介

QAIA 是一类经典算法，在普通计算机上用经典方式模拟量子力学或专用物理硬件的行为。题面给出的参考实现是 MindQuantum 的 qaia 模块：<https://atomgit.com/mindspore/mindquantum/tree/master/mindquantum/algorithm/qaia>。

三种算法的简介：

- **模拟分叉（SB）**：把离散二值变量转成连续的位置和动量，把优化问题嵌入经典哈密顿运动方程。系统从单阱稳定态出发，参数随时间变化迫使它"分叉"成多个能量阱，粒子落入的状态对应问题的局部极小。
- **模拟相干伊辛机（SimCIM）**：用随机微分方程模拟相干伊辛机（光纤环里的光学参量振荡器）。每个自旋是限制在 $[-1, 1]$ 内的连续变量，随着参量增益增大，振幅被推向边界，自旋落到低能量组态。
- **局部量子退火（LQA）**：用基于梯度的经典优化来模拟量子退火。"局部"指不像传统量子退火那样整体更新多比特量子态，而是按梯度分别更新各个量子态。

#### 7.2 附录 II：无线通信流程

题面列了 7 步：信源编码、LDPC 编码、调制、信道传输、解调和 LLR 生成、LDPC 译码、信源译码。参赛者要做的是第 6 步 LDPC 译码。

与数据有关的两个信息：调制用 **16-QAM**，信道噪声用 **AWGN**（加性高斯白噪声）。

#### 7.3 附录 III：Ising 模型

传统 Ising 模型只有两体相互作用（式 A1），高阶 Ising 模型加入多体相互作用（式 A2），两个公式见第一部分。经过变换 $s_i = (1-\sigma_i) / 2$，传统 Ising 模型对应 QUBO 问题，高阶 Ising 模型对应 HUBO 问题。

#### 7.4 参考文献

| 编号 | 论文 | 在题目中的角色 |
|---|---|---|
| [1] | [Deep unfolded local quantum annealing，Physical Review Research 6, 043325 (2024)](https://doi.org/10.1103/PhysRevResearch.6.043325) | 深度展开（DU）；BPSK 约定下 LLR 的参考公式 |
| [2] | [Maximum Likelihood Channel Decoding with Quantum Annealing Machine，IEEE (2020)](https://ieeexplore.ieee.org/abstract/document/9366137) | 式 (1) 的高阶 Ising 形式；dSB |
| [3] | [High-performance combinatorial optimization based on classical mechanics，Science Advances (2021)](https://doi.org/10.1126/sciadv.abe7953) | 模拟分叉算法（SB） |

### 8. 公开数据实测

#### 8.1 规模

- `publish_20261125.zip` 里有 36 组测试数据：12 种码长码率组合，每种 3 个 SNR，每组 100 帧。
- `publish.in` 是单独一组：$N=1944$，$K=1458$，$B=500$，SNR = 10.3。

| 码长 $N$ | 码率 | $K$ | SNR（低 / 中 / 高） | 信息位参与校验数（低 / 中 / 高） | 不解码的误码率（低 / 中 / 高） |
|---|---|---|---|---|---|
| 648 | 1/2 | 324 | 6.1 / 6.8 / 7.0 | 8 / 8 / 5 | 14.19% / 12.26% / 11.94% |
| 1296 | 1/2 | 648 | 6.1 / 6.8 / 7.0 | 5 / 8 / 5 | 14.02% / 12.45% / 11.90% |
| 1944 | 1/2 | 972 | 6.1 / 6.8 / 7.0 | 6 / 7 / 5 | 13.81% / 12.42% / 12.00% |
| 3888 | 1/2 | 1944 | 6.1 / 6.8 / 7.0 | 7 / 6 / 8 | 13.86% / 12.41% / 12.05% |
| 648 | 2/3 | 432 | 9.1 / 9.6 / 10.0 | 4 / 3 / 3 | 7.59% / 6.53% / 6.12% |
| 1296 | 2/3 | 864 | 9.1 / 9.6 / 10.0 | 2 / 4 / 3 | 7.68% / 6.65% / 5.84% |
| 1944 | 2/3 | 1296 | 9.1 / 9.6 / 10.0 | 4 / 2 / 2 | 7.57% / 6.51% / 6.01% |
| 3888 | 2/3 | 2592 | 9.1 / 9.6 / 10.0 | 3 / 3 / 4 | 7.60% / 6.65% / 5.95% |
| 648 | 3/4 | 486 | 10.6 / 11.0 / 11.5 | 2 / 2 / 2 | 4.86% / 4.21% / 3.45% |
| 1296 | 3/4 | 972 | 10.6 / 11.0 / 11.5 | 2 / 2 / 2 | 4.89% / 4.22% / 3.60% |
| 1944 | 3/4 | 1458 | 10.6 / 11.0 / 11.5 | 2 / 2 / 2 | 4.88% / 4.22% / 3.55% |
| 3888 | 3/4 | 2916 | 10.6 / 11.0 / 11.5 | 2 / 2 / 2 | 4.90% / 4.17% / 3.49% |

说明：

- "信息位参与校验数"指一个信息位出现在多少个校验方程里。同一个码里所有信息位的这个数相同。
- "不解码的误码率"指直接按 LLR 的符号判决得到的信息位误码率，是译码器要压低的起点。
- 所有 SNR 取值都落在题面给的范围内。
- 发布数据（$N=1944$，码率 3/4，SNR 10.3）的不解码误码率是 5.35%。

#### 8.2 两处和题面描述不一样的地方

- **行重不是固定的 7**。题面说"样例代码中校验矩阵是行正则的，每行 7 个非零元素"。公开数据里每行的非零元素数在 5 到 9 之间，例如 648、码率 1/2 的三组分别是 9、9、6。算法不要假设行重恒定。
- **同一组合在不同 SNR 下用的矩阵不同**。上表里同一行的"信息位参与校验数"随 SNR 变化，说明校验矩阵本身不一样。

#### 8.3 LLR 的分布

发布数据的 LLR 按真实比特对齐后（答案为 1 的位置取负号），均值 7.56，中位数 5.54，99% 分位 27.4，分布明显右偏，不是单一的高斯分布。这和题面说的 16-QAM 解映射一致：不同比特的可靠程度不同。题面也说明了 LLR 的整体缩放不重要，只有符号和相对大小有意义。

### 9. 需要注意的地方

1. **输出 $N$ 比特，BER 只算前 $K$ 位**。要输出完整码字，但 BER 只统计信息位。
2. **BP、min-sum、比特翻转都不能用**，既不能当主译码器，也不能对 QAIA 的输出做后处理。后处理还不能迭代，只能对最终输出变量更新一次。
3. **每个码字最多 6 条轨迹，每条轨迹最多 50 步**。轨迹之间不能交换信息，各轨迹的更新公式与超参数表必须相同；一步只更新了一部分参数时，下一次更新就算下一步。并行副本和失败检测的计数边界见第 2.1 节。
4. **参数规模和 512 KB 上限有冲突**。按题面演示的形式，$N=3888$、$N_\text{steps}=50$ 时，一张 $N_\text{steps} \times N$ 的参数表有 194,400 个数，三张这样的表加一张 $\lambda$ 表很容易超过 512 KB。题面允许减少超参数数量。
5. **评测数据不公开**。参数要对随机生成的数据有效；不同码长可以分别保存参数。
6. **规模上限**。单个测试点最多 $B=500$ 帧、$N=3888$、50 步，要在 120 秒内完成，内存 1024 MiB。

### 10. 题面没有说明的

- 训练好的参数怎么随代码提交。题面只说所有文件合计小于 512 KB。
- 赛题组公告已明确依据代码和报告检查合规性；这里收录的材料未说明报告的格式、模板或提交方式。
- 公告有两处计数没有进一步说明：一是"一步迭代中每一个公式只能使用一次"，同一个更新公式先后用于不同的节点子集时是否算重复使用；二是后处理"只能对最终输出变量更新一次"，由多个终态求共识态、把候选重新编码成码字、在候选中择优，各算不算一次更新。
- 评分时每种码长码率组合有几个 SNR 点。题面说覆盖 12 种码长码率组合，公开样例是每种 3 个。
- 题面两次提到"样例代码"（sample code），一次说调制方式是 16-QAM，一次说校验矩阵行正则。但题目页面上只有三个数据文件的下载链接，没有看到样例代码。
