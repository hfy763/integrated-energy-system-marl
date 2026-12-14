# 综合能源系统 MARL 算法与训练设计

> 文档版本：1.0  
> 编写基准：当前工作区代码快照（2026-12-14）  
> 范围：`IntegratedEnergyEnv` 多智能体接口、观测/动作/奖励、Actor/Critic、Rollout、GAE、PPO、训练数据和检查点。

## 0. 实现状态与术语

- **已实现**：代码中存在完整调用链并在训练或评估中执行。
- **已定义但未完整实现**：接口或结构存在，但未进入主链路，或功能不完整。
- **未实现**：当前代码中没有对应计算。
- **待确定/候选扩展**：无法从当前代码确认的目标或设计。

本文所说的 MAPPO 是当前代码中的具体实现：建筑层和社区层各有一个共享连续 Actor、一个共享集中式 Critic，分别进行 PPO 更新。它不是对标准 MAPPO 的泛化承诺，也不包含当前代码未实现的价值裁剪、KL 提前停止、约束优化或城市级智能体。

## 1. 多智能体强化学习总体架构

```mermaid
flowchart TD
    OBS_B[6个建筑局部观测] --> AB[共享建筑 Actor]
    AB --> ACT_B[建筑4维动作]
    ACT_B --> ENV[IntegratedEnergyEnv]
    ENV --> OBS_C[3个社区局部观测]
    OBS_C --> AC[共享社区 Actor]
    AC --> ACT_C[社区4维动作]
    ENV --> REW[9个智能体奖励]
    GSB[47维建筑全局状态] --> CB[建筑集中式 Critic]
    GSC[59维社区全局状态] --> CC[社区集中式 Critic]
    REW --> GAE[分回合GAE]
    CB --> GAE
    CC --> GAE
    GAE --> PPO[建筑/社区PPO更新]
    AB --> PPO
    AC --> PPO
```

训练采用集中训练、分散执行（CTDE）：

- 执行时，Actor 只读取各自层级智能体的局部观测；
- 训练时，Critic 读取跨建筑、社区和公共设备的集中式全局状态；
- 建筑和社区分别有独立的 Actor/Critic 网络和优化器；
- 同类智能体共享网络参数。

## 2. MAPPO/PPO 与 CTDE 训练模式

### 2.1 当前 CTDE 的具体形式

- 建筑 Actor：6 个建筑共享；
- 社区 Actor：3 个社区共享；
- 建筑 Critic：一个网络一次输出 6 个建筑智能体价值；
- 社区 Critic：一个网络一次输出 3 个社区智能体价值；
- Actor 不使用 Critic 状态；
- 评估阶段不调用 Critic。

Critic 是集中式的，但 Actor 之间没有显式通信、注意力机制或智能体 ID one-hot 输入。

### 2.2 两阶段顺序决策

同一时间步中：

1. 6 个建筑 Actor 基于当前建筑观测同时产生动作；
2. 建筑物理状态先更新；
3. 社区 Actor 基于更新后的建筑状态产生动作；
4. 社区公共设备和城市电网络再更新；
5. 两个阶段的智能体都接收该完整时间步的最终奖励。

因此，逻辑上是一个“建筑先动、社区后动”的两阶段决策。当前 GAE 和 PPO 不显式编码 Stackelberg 或异步博弈结构，只把两阶段动作分别存入各自的 Episode 轨迹。

## 3. 智能体层级、数量和职责

### 3.1 数量

| 智能体类型 | 数量 | 网络输出/输入规模 |
|---|---:|---|
| 建筑智能体 | 6 | 20 维观测 → 4 维动作 |
| 社区智能体 | 3 | 18 维观测 → 4 维动作 |
| 城市智能体 | 0 | 未实现 |
| 学习智能体合计 | 9 | |

智能体 ID 由环境按配置顺序生成：

```text
building:{community_name}:{building_name}
community:{community_name}
```

### 3.2 建筑智能体职责

建筑智能体的 4 个动作分别控制：

- HVAC 模式与运行比例；
- 建筑电池功率比例；
- 建筑生活热水水箱充热比例；
- 建筑生活热水水箱放热比例。

建筑智能体的决策目标由约束关系间接体现：

- 城市购电成本共享；
- 建筑舒适度越界成本；
- 建筑生活热水未满足与超额成本。

### 3.3 社区智能体职责

社区智能体的 4 个动作分别控制：

- 社区公共电池功率比例；
- 社区公共生活热水水箱充热比例；
- 为社区第 1 栋建筑请求的公共热水分配比例；
- 为社区第 2 栋建筑请求的公共热水分配比例。

社区动作通过降低共享购电成本、减少本社区总热水未满足/超额获得训练信号。社区智能体当前没有直接舒适度奖励项。

## 4. Actor 网络结构

### 4.1 建筑 Actor

```text
输入：20
Linear(20, 128) → ReLU
Linear(128, 128) → ReLU
Linear(128, 4) → 连续动作均值
log_std：4 个可学习参数，初值为 log(0.5)
```

### 4.2 社区 Actor

```text
输入：18
Linear(18, 128) → ReLU
Linear(128, 128) → ReLU
Linear(128, 4) → 连续动作均值
log_std：4 个可学习参数，初值为 log(0.5)
```

### 4.3 分布与动作变换

基础分布为对角正态分布：

\[
z_t\sim\mathcal N\left(\mu_\theta(o_t),
\exp(\ell_\theta)\right)
\]

其中 \(\ell_\theta\) 是当前 Actor 的 4 维 `log_std` 参数。

动作经 Tanh 和逐维仿射映射到物理区间：

\[
r=\tanh(z)
\]

\[
a
=a_\text{low}
+\frac{a_\text{high}-a_\text{low}}{2}
\left(r+1\right)
\]

也可以写成：

\[
a=\text{offset}+\text{scale}\odot\tanh(z)
\]

建筑动作边界：

\[
[-1,-1,0,0]
\le a_b\le
[1,1,1,1]
\]

社区动作边界：

\[
[-1,0,0,0]
\le a_c\le
[1,1,1,1]
\]

### 4.4 对数概率

对第 \(d\) 个动作：

\[
\log\pi(a_d\mid o)
=\log\mathcal N(z_d;\mu_d,\sigma_d)
-\log\left(1-\tanh^2z_d\right)
-\log(\text{scale}_d)
\]

联合 log_prob 是 4 个维度之和：

\[
\log\pi(a\mid o)
=\sum_{d=1}^{4}\log\pi(a_d\mid o)
\]

PPO 更新使用采样前的原始动作 \(z\) 和对应 `raw_continuous_actions`，避免对已截断动作反算。

### 4.5 确定性动作

评估时：

\[
a^\text{det}
=\text{offset}+\text{scale}\odot\tanh(\mu_\theta(o))
\]

不使用随机采样。

### 4.6 熵估计

当前 `entropy()` 对基础分布进行 `rsample()`，计算一次经 Tanh/仿射修正后的负 log_prob 样本均值。这是随机估计，不是解析的变换后动作熵。

## 5. Critic 网络结构

### 5.1 建筑 Critic

```text
输入：47
Linear(47, 128) → ReLU
Linear(128, 128) → ReLU
Linear(128, 6) → 6个建筑价值
```

### 5.2 社区 Critic

```text
输入：59
Linear(59, 128) → ReLU
Linear(128, 128) → ReLU
Linear(128, 3) → 3个社区价值
```

Critic 在每个决策时刻对同类全部智能体输出价值向量。共享 Critic 的参数用于所有同类智能体，但没有单独 agent embedding。

## 6. 观测空间设计

### 6.1 建筑观测：20 维

建筑观测顺序和计算如下：

| 索引 | 含义 | 计算 |
|---:|---|---|
| 0 | 室内温度 | \((T_\text{in}-24)/(27-24)\) |
| 1 | 室外温度 | \((T_\text{out}+4.2)/(37.3+4.2)\) |
| 2 | 不可调电负荷 | \(P^\text{base}/50\) |
| 3 | 建筑光伏可用 AC 功率 | \(P^\text{PV,AC}/P^\text{PV,limit}_b\) |
| 4 | 建筑电池 SOC | \(E_\text{bat}/E_\text{cap}\) |
| 5 | 建筑水箱能量比 | \(E_\text{tank}/E_\text{tank,eff}\) |
| 6 | 生活热水需求 | \(D_\text{DHW}/8\) |
| 7 | 日内时间比例 | `(h*3600+m*60+s+microsecond)/86400` |
| 8 | 社区类型码 | 住宅 0、商业 0.5、办公 1.0 |
| 9 | HVAC 额定供热输入功率 | 相对所有建筑类型最大值 |
| 10 | HVAC 额定制冷输入功率 | 相对所有建筑类型最大值 |
| 11 | HVAC 额定供热量 | 相对所有建筑类型最大值 |
| 12 | HVAC 额定制冷量 | 相对所有建筑类型最大值 |
| 13 | 光伏 AC 上限 | 相对所有建筑类型最大值 |
| 14 | 电池可用充电功率 | 相对所有建筑类型最大值 |
| 15 | 电池可用放电功率 | 相对所有建筑类型最大值 |
| 16 | 水箱可用充热功率 | 相对所有建筑类型最大值 |
| 17 | 水箱可用放热功率 | 相对所有建筑类型最大值 |
| 18 | 所属社区公共电池 SOC | \(E/E_\text{cap}\) |
| 19 | 所属社区公共水箱能量比 | \(E/E_\text{eff}\) |

注意：

- 索引 8 编码的是 `community_type`，不是 5 种 `building_type` 的细分 one-hot；
- 同社区的 2 栋建筑使用相同类型码；
- 观测没有统一 clip 到 [0,1]；负荷、温度或越界量可能超过 1；
- 设备能力相对值由当前 `BUILDING_PARAMETERS` 动态求最大值，当前最大建筑为 2 倍配置。

### 6.2 社区观测：当前 18 维

公共和聚合部分：

| 索引 | 含义 | 计算 |
|---:|---|---|
| 0 | 公共光伏可用 AC 功率 | 相对本社区公共光伏 AC 上限 |
| 1 | 公共电池 SOC | \(E/E_\text{cap}\) |
| 2 | 公共电池可用充电功率 | 相对公共电池最大充电功率 |
| 3 | 公共电池可用放电功率 | 相对公共电池最大放电功率 |
| 4 | 公共水箱能量比 | \(E/E_\text{eff}\) |
| 5 | 公共水箱可用充热功率 | 相对公共水箱最大充热功率 |
| 6 | 公共水箱可用放热功率 | 相对公共水箱最大放热功率 |
| 7 | 所属建筑净功率之和 | 非负除以 90 kW，负值除以 15 kW，不截断 |
| 8 | 日内时间比例 | 同建筑观测 |
| 9 | 建筑电池总 SOC | 建筑电池能量和 / 容量和 |
| 10 | 建筑电池可用充电功率比 | 可用充电功率和 / 额定充电功率和 |
| 11 | 建筑电池可用放电功率比 | 可用放电功率和 / 额定放电功率和 |

逐建筑部分。当前每社区 2 栋，因此从索引 12 开始，每栋占 3 维：

| 局部索引 | 含义 | 计算 |
|---:|---|---|
| 0 | 建筑室内温度 | 与建筑观测索引 0 相同 |
| 1 | 建筑生活热水需求 | \(D/8\) |
| 2 | 建筑本地热水供应 | \(S^\text{local}/(P_\text{max,tank}^{dis}\Delta t)\) |

当前维度公式：

\[
\dim(o_c)=12+3N_{b,c}
\]

当前 \(N_{b,c}=2\)，所以每个社区为 18 维。`COMMUNITY_OBSERVATION_DIM_BY_TYPE` 当前把三个社区类型都硬编码为 18；如果社区建筑数发生改变，观测函数生成长度会变化，但空间描述和 Actor 输入仍需要同步修改。

### 6.3 建筑 Critic 状态：47 维

建筑 Critic 状态不是 6 个建筑观测的简单拼接。

对 6 栋建筑，每栋取建筑观测的 6 个字段：

\[
\left[
o^{b}_0,o^{b}_4,o^{b}_5,o^{b}_2,o^{b}_3,o^{b}_6
\right]
\]

即：

- 室内温度；
- 电池 SOC；
- 水箱能量比；
- 基础负荷；
- 光伏；
- 热水需求。

6 栋贡献：

\[
6\times 6=36
\]

对 3 个社区，每个取社区观测的 3 个字段：

\[
\left[o^{c}_1,o^{c}_4,o^{c}_0\right]
\]

即：

- 公共电池 SOC；
- 公共水箱能量比；
- 公共光伏。

3 个社区贡献：

\[
3\times 3=9
\]

最后增加所有智能体共享的：

- 室外温度归一化值；
- 日内时间比例。

因此：

\[
\dim(s_B)=36+9+2=47
\]

### 6.4 社区 Critic 状态：59 维

对 6 栋建筑，每栋取 8 个字段：

\[
\left[
o^{b}_0,
o^{b}_4,
o^{b}_5,
\tilde P_b^\text{net},
o^{b}_2,
o^{b}_3,
o^{b}_6,
\tilde S_b^\text{local}
\right]
\]

分别为：

- 室内温度；
- 电池 SOC；
- 水箱能量比；
- 建筑净功率分段归一化；
- 基础负荷；
- 光伏；
- 热水需求；
- 本地热水供应统一参考归一化。

6 栋贡献：

\[
6\times 8=48
\]

3 个社区各取公共电池、公共水箱、公共光伏 3 个字段：

\[
3\times 3=9
\]

共享室外温度、时间 2 维：

\[
\dim(s_C)=48+9+2=59
\]

社区 Critic 包含全部 6 栋建筑和全部 3 个公共设备状态，因此其状态覆盖整个城市的主要可控与外部环境信息。

## 7. 动作空间设计与解码

### 7.1 建筑动作

| 索引 | 名称 | 范围 | 解码 |
|---:|---|---|---|
| 0 | `hvac` | [-1,1] | >0 供热，<0 制冷，0 关闭；绝对值是运行比例 |
| 1 | `battery` | [-1,1] | 正充电，负放电，0 空闲 |
| 2 | `tank_charge` | [0,1] | 乘以建筑水箱最大充热功率 |
| 3 | `tank_discharge` | [0,1] | 乘以建筑水箱最大放热功率 |

\[
P^\text{tank,ch,cmd}_b
=a_2P^\text{tank,ch,max}_b
\]

\[
P^\text{tank,dis,cmd}_b
=a_3P^\text{tank,dis,max}_b
\]

### 7.2 社区动作

| 索引 | 名称 | 范围 | 解码 |
|---:|---|---|---|
| 0 | `battery` | [-1,1] | 公共电池功率比例 |
| 1 | `tank_charge` | [0,1] | 乘以公共水箱最大充热功率 |
| 2 | `dhw_allocation:building_1` | [0,1] | 乘以公共水箱最大放热功率和 \(\Delta t\) |
| 3 | `dhw_allocation:building_2` | [0,1] | 同上 |

\[
Q_{c,b}^\text{request}
=a_{c,b}P_{c,\max}^{pub,dis}\Delta t
\]

动作解码阶段不按建筑剩余需求裁剪。实际公共热水可供量不足时，由社区热水总线同比缩减。

### 7.3 离散动作

`ActionSpaceDescription` 保留了 `continuous/discrete` 类型和 `discrete_values` 字段，但当前所有智能体的动作空间都是连续动作，PPO 更新、Buffer 和 Actor 不接受离散动作。

## 8. 环境状态更新与智能体交互流程

### 8.1 完整一步

1. 环境读取时刻 \(t\) 的天气和建筑数据；
2. 建筑 Actor 采样 \(a^B_t\in\mathbb R^{6\times 4}\)；
3. 6 栋建筑执行设备动作，更新室温、电池、水箱和本地 DHW；
4. 生成社区观测；
5. 社区 Actor 采样 \(a^C_t\in\mathbb R^{3\times 4}\)；
6. 公共设备、社区热水分配和城市电网络更新；
7. 计算最终奖励 \(r^B_t,r^C_t\)；
8. `step_count` 加 1；
9. 生成时刻 \(t+1\) 的下一步观测。

### 8.2 环境数据窗口

单个训练 Episode：

- 使用 169 条连续小时记录；
- 执行 168 次交互；
- 最后一条记录用于第 168 次交互之后的下一状态；
- `done=True` 后不再在同一窗口继续训练。

## 9. 奖励函数组成、计算及权重

### 9.1 电网共享项

当前奖励不使用真实电价，而使用购电量除以固定参考功率：

\[
z_t^\text{grid}
=\frac{P_t^\text{import}\Delta t}
{P_\text{ref}\Delta t}
=\frac{P_t^\text{import}}{P_\text{ref}}
\]

当前：

- \(P_\text{ref}=252.1606015\) kW；
- `weights.grid_import=1.0`。

全部智能体数量：

\[
A=N_B+N_C=6+3=9
\]

每个智能体承担：

\[
s_t=\frac{w_gz_t^\text{grid}}{A}
=\frac{z_t^\text{grid}}{9}
\]

因此 9 个共享项之和等于完整城市购电成本。

### 9.2 单建筑生活热水归一化

对建筑 \(b\)：

\[
\text{tol}_{b,t}
=0.05D_{b,t}
\]

\[
E_{b,t}
=\max\left(
S_{b,t}-D_{b,t}-\text{tol}_{b,t},
0
\right)
\]

若 \(D_{b,t}>0\)：

\[
\tilde U_{b,t}=\frac{U_{b,t}}{D_{b,t}},
\qquad
\tilde E_{b,t}=\frac{E_{b,t}}{D_{b,t}}
\]

若 \(D_{b,t}=0,S_{b,t}>0\)：

\[
\tilde U_{b,t}=0,
\qquad
\tilde E_{b,t}
=\frac{2S_{b,t}}{1\ \mathrm{kWh_th}}
\]

若需求和供给都为 0，则两项均为 0。

### 9.3 建筑舒适度项

\[
c_{b,t}
=\frac{
\left(\delta^-_{b,t}+\delta^+_{b,t}\right)\Delta t
}{
\left(T_\text{max}-T_\text{min}\right)\Delta t
}
=\frac{
\delta^-_{b,t}+\delta^+_{b,t}
}{
3\ \mathrm{K}
}
\]

\[
C^\text{comfort}_{b,t}
=w_\text{comfort}c_{b,t}
\]

舒适度项只惩罚越界，不给舒适区内正奖励。

### 9.4 建筑总成本

建筑 DHW 共享比例为 0.5：

\[
C_{b,t}
=s_t
+w_u\left(0.5\tilde U_{b,t}\right)
+w_e\left(0.5\tilde E_{b,t}\right)
+w_\text{comfort}c_{b,t}
\]

\[
r_{b,t}=-C_{b,t}
\]

### 9.5 社区总成本

社区对本社区各建筑归一化热水指标求和，再使用 0.5 的社区共享比例：

\[
C_{c,t}
=s_t
+w_u\left(0.5\sum_{b\in c}\tilde U_{b,t}\right)
+w_e\left(0.5\sum_{b\in c}\tilde E_{b,t}\right)
\]

\[
r_{c,t}=-C_{c,t}
\]

社区智能体没有舒适度项。

### 9.6 当前权重

| 参数 | 值 |
|---|---:|
| 购电权重 | 1.0 |
| DHW 未满足权重 | 5.0 |
| DHW 超额权重 | 0.5 |
| 舒适度权重 | 3.0 |
| DHW 超供容差 | 需求的 5% |
| 零需求超额参考量 | 1.0 kWh_th |
| 零需求超额倍数 | 2.0 |
| 建筑 DHW 共享比例 | 0.5 |
| 社区 DHW 共享比例 | 0.5 |

### 9.7 奖励中未包含的内容

当前奖励没有：

- 外送收益；
- 弃电惩罚；
- 储能终端 SOC 约束；
- 电池循环成本；
- 需量峰值成本；
- 供电缺口成本（电网络 `supply_gap` 当前恒为 0）；
- 碳成本；
- 设备效率损耗的独立成本。

## 10. 数据接口与 Episode 生成

### 10.1 数据来源

`MAPPODataSet.from_csv_directory("data")` 读取：

- `data/building_data/residential_1.csv`
- `data/building_data/residential_2.csv`
- `data/building_data/independent_commercial.csv`
- `data/building_data/street_commercial.csv`
- `data/building_data/small_office_building.csv`
- `data/building_data/medium_office_building.csv`
- `data/weather/weather.csv`

当前每个文件有 8784 条数据记录。

建筑 CSV 字段：

- `year`
- `month`
- `day`
- `hour_ending`
- `non_shiftable_load`
- `dhw_demand`
- `indoor_dry_bulb_temperature`
- `occupant_count`

天气 CSV 字段：

- `outdoor_dry_bulb_temperature`
- `diffuse_solar_irradiance`
- `direct_solar_irradiance`

时间戳由建筑文件参考序列构造，`hour_ending` 减 1 后作为该小时起点，并统一解释为 `Asia/Shanghai` 时区。

### 10.2 数据用途

- `non_shiftable_load`：建筑不可调电负荷，kW；
- `dhw_demand`：生活热水需求，kWh_th；
- `indoor_dry_bulb_temperature`：仅用于 Episode 初始室内温度；
- `occupant_count`：已加载并计入数据 SHA-256，但当前不参与物理计算、观测或奖励；
- 天气辐照：同时驱动建筑光伏和社区公共光伏；
- 太阳得热：训练环境没有赋值，保持 0。

### 10.3 训练/评估划分

\[
N_\text{train-end}
=\lfloor 0.8N\rfloor
\]

当前 \(N=8784\)：

- 训练区间末尾索引为 7027；
- 训练记录为 0–7026；
- 评估从索引 7027 开始。

训练窗口长度为：

\[
168+1=169
\]

可用训练起点数：

\[
7027-169+1=6859
\]

即起点 0–6858。每批抽取 8 个起点，批内不放回，但不同批次之间可能重复，窗口也可能重叠。

评估固定使用从 7027 开始的 169 条连续记录，执行 168 步。20% 验证区中其余记录不会用于当前评估。

### 10.4 初始环境状态

每个 Episode reset 时：

- 室内温度取窗口首条数据的 `indoor_dry_bulb_temperature`；
- 每栋建筑电池 SOC 在 [0.1,0.9] 均匀随机；
- 每个公共电池 SOC 在 [0.1,0.9] 均匀随机；
- 每栋建筑和每个社区的水箱温度在 [20,55] ℃ 均匀随机；
- 随机数使用全局 NumPy RNG，由训练种子控制；
- 训练检查点保存全局随机状态。

## 11. 经验采集与轨迹存储

每个 Episode 分别生成一个建筑 `PhaseEpisode` 和一个社区 `PhaseEpisode`。

### 11.1 建筑轨迹

张量形状以当前 168 步、6 个建筑为例：

| 字段 | 形状 |
|---|---|
| `observations` | `[168, 6, 20]` |
| `global_states` | `[168, 47]` |
| `continuous_actions` | `[168, 6, 4]` |
| `raw_continuous_actions` | `[168, 6, 4]` |
| `old_log_probs` | `[168, 6]` |
| `old_values` | `[168, 6]` |
| `rewards` | `[168, 6]` |
| `bootstrap_values` | `[6]` |
| `advantages` / `returns` | `[168, 6]` |

### 11.2 社区轨迹

| 字段 | 形状 |
|---|---|
| `observations` | `[168, 3, 18]` |
| `global_states` | `[168, 59]` |
| `continuous_actions` | `[168, 3, 4]` |
| `raw_continuous_actions` | `[168, 3, 4]` |
| `old_log_probs` | `[168, 3]` |
| `old_values` | `[168, 3]` |
| `rewards` | `[168, 3]` |
| `bootstrap_values` | `[3]` |
| `advantages` / `returns` | `[168, 3]` |

默认 `batch_episodes=8` 时，一次 PPO 更新前：

- 建筑批观测形状为 `[1344, 6, 20]`；
- 社区批观测形状为 `[1344, 3, 18]`；
- 每批建筑样本数为 8064；
- 每批社区样本数为 4032。

## 12. 优势函数及回报计算

GAE 在每个 Episode 内独立计算，不跨 Episode 边界。

对智能体 \(i\)、时间 \(t\)：

\[
\delta_t^i
=r_t^i+\gamma V_\phi\left(s_{t+1}\right)^i
-V_\phi\left(s_t\right)^i
\]

\[
A_t^i
=\delta_t^i
+\gamma\lambda A_{t+1}^i
\]

最后一个时间步使用保存的 `bootstrap_values` 作为下一价值，初始向后递推项为 0：

\[
A_{T-1}^i
=\delta_{T-1}^i
\]

回报：

\[
R_t^i=A_t^i+V_\phi\left(s_t\right)^i
\]

训练批中所有 Episode 拼接后，对建筑层全部优势一起做标准化：

\[
\hat A
=\frac{A-\mu_A}{\sigma_A+10^{-8}}
\]

社区层独立做同样的标准化。

### 12.1 当前 bootstrap 实现细节

第 168 步结束后：

1. 先在下一时刻观测/状态下计算建筑 Critic bootstrap 值；
2. 建筑 Actor 采样一个下一步建筑动作并执行，但不把该动作加入轨迹；
3. 再计算社区 Critic bootstrap 值。

因此社区 bootstrap 状态包含一次额外的“下一步建筑阶段”更新。这保证社区下状态与其两阶段时序一致，但该步骤不属于当前 Episode 的 168 个训练交互，应在后续修改 GAE 时特别审查。

## 13. PPO 策略更新机制

### 13.1 每批更新

1. 收集 8 个 Episode；
2. 按建筑/社区分别拼接 Episode；
3. 对两层优势分别标准化；
4. 每层执行 5 个 epoch；
5. 每个 epoch 打乱全部“小时索引”；
6. 每 64 个小时构成一个 minibatch；
7. minibatch 内再展平全部智能体，形成共享 Actor 的样本。

### 13.2 策略比

\[
\rho_t(\theta)
=\exp\left[
\log\pi_\theta(a_t\mid o_t)
-\log\pi_{\theta_\text{old}}(a_t\mid o_t)
\right]
\]

\[
L^\text{CLIP}
=\mathbb E_t
\left[
\min\left(
\rho_t\hat A_t,
\operatorname{clip}
\left(\rho_t,1-\epsilon,1+\epsilon\right)\hat A_t
\right)
\right]
\]

Actor 损失：

\[
L^\text{actor}
=-L^\text{CLIP}
-\beta\hat H
\]

当前 \(\epsilon=0.2,\ \beta=0.01\)。

### 13.3 Critic 损失

\[
L^\text{critic}
=\mathbb E_t
\left[
\left(V_\phi(s_t)-R_t\right)^2
\right]
\]

当前 Critic 损失不使用 PPO 价值裁剪。

### 13.4 优化器与梯度

- Actor、Critic 各使用独立 Adam；
- 建筑和社区也各自独立；
- 共 4 个优化器；
- 梯度范数裁剪阈值 0.5；
- 先执行 Actor 反向和更新，再执行当前 minibatch 的 Critic 反向和更新。

### 13.5 更新诊断

每次更新记录：

- Actor loss；
- Critic MSE；
- 连续动作熵估计；
- 近似 KL：

\[
\widehat{KL}
=\mathbb E\left[(\rho-1)-\log\rho\right]
\]

- clip fraction。

当前近似 KL 和 clip fraction 只用于记录，不触发早停。

## 14. 训练超参数

`TrainingConfig` 默认值：

| 参数 | 当前默认值 |
|---|---:|
| 数据目录 | `""`，CLI 默认 `data` |
| 训练种子 | 0 |
| 评估种子 | 10000 |
| 总 Episode | 2000 |
| 每批 Episode | 8 |
| Episode 交互步数 | 168 |
| 折扣因子 \(\gamma\) | 0.99 |
| GAE \(\lambda\) | 0.95 |
| Actor 学习率 | \(3\times10^{-4}\) |
| Critic 学习率 | \(3\times10^{-4}\) |
| PPO clip \(\epsilon\) | 0.2 |
| 更新 epoch | 5 |
| minibatch 小时数 | 64 |
| 连续动作熵系数 | 0.01 |
| 梯度裁剪范数 | 0.5 |
| 设备 | `auto` |
| 输出根目录 | `outputs` |

默认正式配置：

\[
\frac{2000}{8}=250
\]

即 250 次 PPO 更新。每次更新建筑和社区 Actor/Critic 各做 105 个 Adam step：

\[
8\times168=1344\text{ h}
\]

\[
\left\lceil\frac{1344}{64}\right\rceil\times5=105
\]

## 15. 训练流程与模型保存机制

### 15.1 训练入口

```text
python -m integrated_energy.train --data data
```

常用参数：

- `--seed`
- `--total-episodes`
- `--device {auto,cpu,cuda}`
- `--output-root`
- `--resume`

### 15.2 运行目录

新训练默认创建：

```text
outputs/mappo_YYYYMMDD_HHMMSS/
  config.json
  logs/
    episodes.csv
    episode_agent_costs.csv
    updates.csv
    events.out.tfevents.*
  checkpoints/
    episode_XXXX.pt
    latest.pt
  evaluation/
    evaluation_agents.csv
    evaluation_city.csv
    evaluation_summary.json
```

评估摘要同时复制到：

```text
outputs/evaluation/<run_name>.json
```

### 15.3 检查点内容

- 建筑 Actor 参数；
- 社区 Actor 参数；
- 建筑 Critic 参数；
- 社区 Critic 参数；
- 4 个优化器状态；
- `episode_count` 和 `update_count`；
- 训练配置；
- 数据集 SHA-256；
- 窗口采样 RNG 状态；
- Python `random` 状态；
- NumPy 全局 RNG 状态；
- PyTorch CPU RNG 状态；
- 可用时的 CUDA RNG 状态。

每批完成后保存 `episode_XXXX.pt`，再复制为 `latest.pt`。

### 15.4 断点恢复

CLI 从检查点恢复时会：

- 读取检查点中的训练配置；
- 恢复网络与优化器；
- 恢复训练进度和随机状态；
- 检查当前数据 SHA-256 是否与检查点一致。

缺少 `dataset_sha256` 的旧检查点不能通过当前 Trainer 恢复。CLI 恢复时 `--total-episodes` 不会覆盖检查点里的总回合数；如果需延长训练，当前 CLI 没有直接提供覆盖入口。

当前只支持批次边界恢复，不支持 Episode 中途恢复 Rollout。

### 15.5 确定性评估

训练结束或 `total_episodes=0` 时会执行一次评估：

- 使用固定评估种子 10000；
- 使用验证区第一个 169 小时窗口；
- 完成 168 个确定性交互；
- Actor 使用均值经 Tanh 映射的动作；
- 初始电池 SOC 和水箱温度仍按固定种子随机初始化；
- 评估结束后恢复训练全局随机状态。

评估输出 168×9=1512 行智能体记录和 168 行城市记录。

## 16. 训练与评估日志

### 16.1 `episodes.csv`

每个 Episode 一行，包含：

- Episode 编号、批次号；
- 窗口起止索引和时间；
- 建筑/社区奖励；
- 总成本及分项成本；
- 舒适度越界；
- DHW 需求、供应、未满足、超额；
- 购电量；
- 关键连续动作均值和标准差。

### 16.2 `episode_agent_costs.csv`

每个 Episode 的 9 个智能体各一行，包含：

- 智能体 ID、层级、社区、建筑；
- 总成本；
- 购电份额；
- DHW 未满足/超额；
- 舒适度成本；
- 奖励。

### 16.3 `evaluation_agents.csv`

每个评估小时的 9 个智能体各一行，包含：

- 成本；
- 可控电耗；
- 室内温度及舒适越界；
- 建筑本地/社区/总热水供给；
- 光伏、电池、水箱状态；
- 建筑或社区净功率。

### 16.4 绘图脚本

- `plot_training.py`：每 8 个 Episode 取均值，生成 9 类基础训练图；
- `plot_results.py`：从训练与评估 CSV/JSON 生成更完整图组，默认 320 DPI，Episode 每 20 回合取区间最后点，并绘制 50 回合滑动均值。

## 17. 当前训练实现情况和限制

### 17.1 已实现

- 完整的两阶段 Episode 采集；
- 连续 Actor、集中式 Critic；
- Tanh/仿射动作约束和 log_prob 修正；
- 分层 PPO 更新；
- 分 Episode GAE；
- 训练日志、TensorBoard；
- 检查点、随机状态和安全数据摘要校验；
- 固定测试窗口和确定性评估；
- CPU/CUDA 设备选择。

### 17.2 已定义但未完整实现

- 离散动作描述字段存在，但没有离散 Actor 和离散 PPO；
- 环境返回 `done`，但 GAE 不读取通用终止标志，而是按固定 168 步窗口构造 bootstrap；
- 环境接口不是标准 Gym/Gymnasium API；
- 训练自动记录近似 KL 和 clip fraction，但没有自适应 KL 或早停；
- 有单次评估，没有周期性评估和 best model 选择。

### 17.3 未实现

- 城市级智能体；
- 显式通信、注意力或图神经网络；
- 参数共享之外的智能体身份编码；
- 安全强化学习、约束策略、Lagrangian PPO 或动作屏蔽；
- 循环策略、LSTM 或历史窗口编码；
- 模型集成、多随机种子并行训练；
- Episode 中途检查点；
- 真实电价与市场结算；
- 多评估窗口和统计显著性检验；
- 在线部署控制接口。

### 17.4 结构性限制

1. Actor 观测维度硬编码为 20/18，Critic 状态维度硬编码为 47/59。
2. Actor 输出固定 4 维，社区动作默认每个社区 2 栋建筑。
3. 训练和评估日志中社区分配动作索引固定使用第 2、3 维。
4. 数据映射固定为当前 6 个建筑 CSV。
5. 运行时数据加载器只用第一栋建筑序列构造时间戳，没有主动校验所有 CSV 的时间列和长度完全一致；当前测试验证了仓库内数据的一致性。
6. `collect_episode()` 直接访问 HVAC、光伏、电池和水箱；即使物理层允许组件配置变化，MARL 训练链路默认这些组件全部存在。
7. `sample_training_starts()` 每批不放回，但跨批可重复；当前没有训练窗口全局覆盖保证。
8. 若 `total_episodes` 不能被 `batch_episodes` 整除，代码会收集完整一批，最终训练进度可能超过设定总 Episode。
9. 评估只使用一个固定 168 小时窗口，不能代表全年泛化性能。
10. 当前仓库不能证明 2000 Episode 默认训练一定收敛；代码存在不等于已有训练结果或性能结论。
11. `occupant_count` 不参与当前策略，人员行为与需求响应没有建模。
12. `seed_everything()` 控制 Python、NumPy 和 PyTorch RNG，但没有调用 PyTorch 确定性算法开关或设置确定性 cuDNN，因此不能保证跨设备逐位一致。

## 18. 代码与旧版训练设计材料的主要不一致

`智能体训练/MAPPO训练设计补充_V1.1.md` 与当前代码存在以下差异：

1. 旧材料称每批 4 个 Episode；当前默认 8 个。
2. 旧材料称正式训练 1000 Episode；当前默认 2000。
3. 旧材料称 NPZ 数据接口；当前实际是 CSV 加载。
4. 旧材料称仓库中的 8760 小时数据不参与正式训练；当前数据为 8784 小时，并由 `MAPPODataSet.from_csv_directory()` 直接加载。
5. 旧材料描述混合离散/连续动作；当前 Actor、动作空间、Buffer 和 PPO 均为连续动作。
6. 旧材料称真实数据预处理和归一化参考尚未完成；当前代码已实现固定参考值、CSV 映射和数据哈希，但参考值来源仍有待确认。
7. 旧材料写 Python 3.14.6；当前包元数据声明支持 `>=3.11,<3.15`，但 `requirements.txt` 注释面向 Python 3.11 和 CUDA 12.0 驱动，实际运行版本无法仅从源码确认。
8. README 中“项目不定义 agent/reward”和“不是强化学习环境”的表述与当前完整训练链路冲突。

以上均以当前代码行为为准。若后续希望恢复旧设计中某项功能，应先明确设计并获得确认，不能在文档中把旧设计视作已实现。
