# 综合能源系统三级仿真与 MAPPO 训练框架

这是一个同步、固定时间步的综合能源系统科研原型，包含建筑—社区—城市三级物理仿真、建筑/社区多智能体接口、奖励计算和 MAPPO 训练。物理环境不依赖 Gym，城市层负责电网络聚合与电网边界结算，当前不是学习智能体。项目已实现电力和生活热水（DHW）相关的简化模型，但不包含交流潮流、能源市场、空间供暖网络或预测优化器。

详细设计以 [docs/系统总体设计.md](docs/系统总体设计.md)、[docs/物理系统设计.md](docs/物理系统设计.md) 和 [docs/MARL算法与训练设计.md](docs/MARL算法与训练设计.md) 为准。

## 层级与计量边界

`IntegratedEnergyEnv -> City -> Community -> Building -> 设备组件`。`parameters.py` 中的当前配置定义了住宅、商业、办公三个 Community，每个 Community 包含 2 栋 Building，合计 6 栋建筑、6 个建筑智能体和 3 个社区智能体，共 9 个智能体；这些数量、名称和组成都由配置遍历得到，不写入 City、Community 或 Building 的创建逻辑。每个 Community 可独立配置公共 Photovoltaic、公共电池和公共生活热水储热水箱，且只在社区边界记量一次。

当前 Building 配置包含 HVAC、Photovoltaic、Battery 和 DHW ThermalStorage 四类组件；单区热模型由 `Building` 调用 `models/building_thermal.py` 执行。Building 和 Community 分别通过本地 `COMPONENT_CLASSES` 映射直接创建组件，并通过 `self.components` 管理实例。当前没有 `ElectricHeater` 组件，也没有 `component_registry.py`、`component_factory.py` 或 `component_executor.py`。组件配置采用规范名称 `photovoltaic`，不提供 `pv` 别名。

建筑电力边界为：`P_net = P_base + P_hvac + P_tank,e + P_battery_charge - P_battery_discharge - P_pv_ac`。`P_base` 不含 HVAC 耗电，仅在建筑配置的 `other_electric_load.enabled` 为真时计入；DHW 水箱充热通过 `P_tank,e` 进入电力平衡。热侧的 kW_th 不直接加入电力平衡。若未来基础负荷包含 HVAC 耗电，调用方不得再传入重复的 HVAC 电力。

## 动态实例创建

- City 遍历 `CITY_CONFIG["communities"]` 创建 Community。
- Community 遍历 `buildings` 创建 Building，并遍历 `public_components` 创建公共组件。
- Building 和 Community 遍历各自的 `components` 配置，并通过本地 `COMPONENT_CLASSES` 映射创建组件。
- 当前没有通用组件 `enabled: false` 跳过逻辑；`enabled` 只用于 `other_electric_load`。
- 物理实例组成可由配置驱动，但 MARL 的观测、奖励、Rollout 和日志当前直接假设 HVAC、Photovoltaic、Battery 和 DHW ThermalStorage 均存在。删除或新增组件时必须同步检查这些固定接口。

## reset 与 step 执行结构

- Building、Community、City 各只有一个对外 `reset()` 和 `step()`。
- `Building.reset()` 恢复配置或传入的室内温度，清零建筑运行状态和 DHW 状态，并重置全部建筑组件。
- `Community.reset()` 依次重置全部建筑和公共组件，清空净功率、上一时间步 DHW 分配结果及平衡残差。
- `City.reset()` 调用全部社区 reset，清零城市功率边界状态，并通过 `ElectricityNetwork.reset()` 清除母线注入、负荷及线路功率结果。
- Building 和 Community 分别在层级对象的 `step()`/阶段方法中按配置顺序逐一执行组件；当前顺序会影响电池动作所看到的本地净功率。
- `ElectricityNetwork` 只保存和计算电力网络；City 不重复执行建筑或社区内部组件。

## 已实现物理模型

- **Building**：使用 `T_next = T_now + dt/C_eff * (Q_heat - Q_cool - UA*(T_now-T_out) + Q_solar)`。其中 `UA` 的单位为 `kW/K`，`C_eff` 的单位为 `kWh/K`。内部得热固定为零；`solar_heat_gain` 是可选输入，缺省仅按本阶段约定取零。建筑统一采用 `24–27 ℃` 舒适区间，不区分冬夏；温度不做裁剪，只返回越界量。
- **HVAC**：外部传入 `off`、`heating` 或 `cooling` 与运行比例 `u in [0,1]`。模型由额定输入功率和额定冷热量计算输出，冷热模式互斥；不生成控制决策。配置中的 COP 字段当前不参与公式。
- **Photovoltaic**：外部传入漫射辐照 `diffuse_solar_irradiance` 和水平面直接辐照 `direct_solar_irradiance`，组件内部计算 `GHI = diffuse + direct`、`P_DC = rated_dc_power * GHI / reference_irradiance_w_m2`，再计算 `P_AC = min(inverter_efficiency * P_DC, ac_output_limit)`。直流 kWp 与交流 kW 严格区分。
- **Battery**：外部接收一个 `[-1,1]` 连续功率指令，正值为充电、负值为放电、零为空闲，绝对值表示最大充放电功率比例。充电不受本地光伏余量限制，缺口由系统功率平衡补足；放电仍优先满足所属建筑或社区负荷。SOC、最大充放电功率和效率继续限制实际功率，并按 `E_next = E*(1-lambda*dt) + eta_ch*P_ch*dt - P_dis*dt/eta_dis` 更新。
- **ThermalStorage**：内部保存 `energy_kwh_th`，只作为生活热水（DHW）水箱使用，不参与空间供暖或室内温度控制。它支持同一时间步充热与放热，并用单节点模型计算罐体散热。实际充热功率除以 `conversion_efficiency` 后作为等效电功率 `electric_power_kw_e` 计入电力平衡；当前该配置值为 3，但其字段语义仍需进一步确认。
- **City**：代数汇总社区净需求，外部电网购电不设上限；城市剩余功率受 `max_grid_export_power` 限制，当前配置值为 0。网络报告购电、外送、受限外送和母线/支路状态；当前未模拟潮流、电压降、网络损耗或线路容量约束。

## 接口

创建 `IntegratedEnergyEnv(city, dt_hours, external_data)` 后调用 `reset(initial_states=None)`。每个时间步依次调用 `prepare_step()`、`step_building_agents(building_actions)`、`get_community_observations()`、`step_community_agents(community_actions)`：先执行全部建筑物理计算，再基于本步建筑最终净功率生成社区观测，随后执行社区公共设备和城市电力平衡。`step_count` 只在社区阶段完成后推进一次；完整最终状态生成并统一计算奖励后，再读取下一步输入并生成下一步观测，供下一交互或 Episode 末尾 bootstrap 使用。`step(building_actions, community_actions)` 保留为按同一顺序执行完整时间步的便捷入口。上述两个分阶段接口同时支持嵌套名称映射和按智能体 ID 映射。

输入按社区、建筑层级嵌套。标准时间序列接口提供室外温度、建筑不可调电负荷、漫射辐照、水平面直接辐照和 `dhw_demand_kwh_th`；`BuildingInputs.solar_heat_gain` 可提供太阳得热，但正式训练路径当前保持为 0。建筑动作解码为 `HVACCommand`、`BatteryCommand` 和本地 `ThermalStorageCommand`，再组合为 `BuildingCommand`。社区命令包含公共 `BatteryCommand`、公共水箱充热命令和逐建筑 `community_dhw_allocations`，后者单位为 kWh_th。也可通过 `component_inputs` 和 `component_commands` 向已接入的配置组件传递通用输入和命令。DHW 不进入建筑空间室温热平衡。

社区逐建筑热水分配动作保持 `[0,1]`。每栋建筑的请求量按 `动作 × 社区公共水箱最大放热功率 × dt_hours` 映射，不再使用逐建筑固定参考量；总请求超过公共水箱实际可用热量时，由社区热水总线按比例缩减，动作映射阶段不按建筑当前需求裁剪。

建筑和社区状态中的组件快照统一位于 `components` 字典，例如 `state["components"]["photovoltaic"]`。组件名称同时作为配置键、`self.components` 字典键和状态快照键；当前不存在独立注册表。

## 已确认参数口径

参数统一定义在 `config/parameters.py`。City 使用 `CITY_CONFIG` 创建层级与网络，MAPPO Trainer 直接使用 `CITY_CONFIG` 和 `REWARD_PARAMETERS`，而不是把所有参数作为一个 `PARAMETERS` 对象整体注入。住宅楼为建筑基准，小型办公楼沿用基准；独立商业、临街商业和中型办公楼只将随规模变化的容量/功率类字段按 2 倍配置，效率、COP、SOC 和温度边界不放大。组件只执行物理计算。

`CITY_CONFIG` 中四类非住宅建筑标识分别为 `independent_commercial`（独立商业）、`street_commercial`（临街商业）、`small_office_building`（小型办公楼）和 `medium_office_building`（中型办公楼）。

初始室温不作为固定物理初值使用。正式训练和评估时，每个 Episode 从对应建筑数据文件的 `indoor_dry_bulb_temperature` 首行读取初始室内温度，并通过 `Building.reset()` 注入。配置项 `initial_indoor_temperature`（当前为 25 ℃）仅作为调用方未提供初始状态时的物理默认值；训练数据路径会忽略该默认值，不会用其覆盖数据文件中的初始室温。基础负荷、室外温度、Photovoltaic 可用功率和生活热水需求按小时从当前 CSV 数据读取；太阳得热当前保持为 0，设备运行命令由动作解码生成。

建筑光伏观测使用逆变器 AC 侧可用功率，并按该建筑自身的 `ac_output_limit` 归一化。室内温度统一按 `24–27 ℃` 做 Min-Max 归一化，室外温度统一按 `-4.2–37.3 ℃` 归一化。其他用电负荷统一除以 `50 kW`，热水需求统一除以 `8 kWh_th`。建筑观测中的类型码编码的是所属 `community_type`，不是 5 种建筑类型的细分 one-hot：住宅为 0、商业为 0.5、办公为 1.0。HVAC、光伏以及电池、水箱设备的跨建筑参考值均从当前配置动态计算最大值。

社区建筑净功率之和采用正负分段归一化：非负时除以 `90 kW`，负值时除以 `15 kW`，不进行截断。社区内两栋建筑的本地热水供应量统一除以六栋建筑中理论最大单步水箱放热量，即最大放热功率乘当前时间步长。储能、设备可用功率和时间比例等已归一化字段不会再次处理。

社区 Critic 的全局状态沿用相同的单栋建筑净功率正负分段参考值和本地热水供应参考值；Critic 维度及网络结构保持不变。

光伏组件直接接收 `diffuse_solar_irradiance` 和水平面 `direct_solar_irradiance`，在组件内部计算 `GHI = diffuse + direct`，再按 `P_DC = rated_dc_power × GHI / 1000` 和原有逆变器效率、AC 上限计算输出。建筑光伏和社区公共光伏均使用同一行的天气数据。

## 测试

从项目根目录运行：

```text
python -m pytest -q
```

测试所用数值仅用于验证物理公式、状态边界和层级记账，不构成运行时示例参数。

## 物理系统固定动作测试

独立物理测试不加载 MAPPO Actor/Critic，按照 10 个单组件阶段和 1 个多组件协同阶段设置固定动作。程序读取当前 CSV 时间序列中的连续记录，运行 24 个 1 小时时间步，记录初始状态及 24 个步后状态：

```text
python -m integrated_energy.physics_test
```

默认使用 `data/` 中从全年索引 `5179` 开始的 25 条连续记录、随机种子 `0`，保留现有建筑电池、社区电池和水箱随机初始化机制。主动测试动作只施加于办公社区的小型和中型办公楼及其公共设备，其他社区始终保持空闲。结果写入 `outputs/physics_test/`，包含全系统物理状态时序 CSV、实际动作 CSV、物理规则 JSON/Markdown 报告。

## 训练依赖与设备

项目支持 Python `>=3.11,<3.15`，训练框架依赖 PyTorch、NumPy 和 TensorBoard。本地安装开发依赖：

```text
python -m pip install -e ".[dev]"
```

项目统一使用唯一的 `requirements.txt`，当前内容面向 CUDA 12.0、Python 3.11 的服务器训练环境：

```text
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check
```

`requirements.txt` 包含训练、测试和 MAPPO 结果绘图所需的全部依赖。

创建 Python 3.11 环境并安装：

```text
conda create -n integrated-energy python=3.11 -y
conda activate integrated-energy
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check
```

该文件固定 `torch==2.4.1+cu118` 和 `numpy==1.26.4`，适配 CUDA 12.0 驱动。Windows 本地环境可继续使用 CPU 版 PyTorch。GPU 服务器应通过 PyTorch 官方安装命令选择与该服务器 NVIDIA 驱动兼容的 CUDA 版本，再安装本项目依赖。`integrated_energy.marl.resolve_training_device()` 在 CUDA 可用时返回 `cuda`，否则返回 `cpu`；物理仿真环境始终在 CPU 上运行。

## MAPPO 训练

正式训练统一读取 `data/building_data/` 下的 6 栋建筑 CSV 和 `data/weather/weather.csv`：

```text
python -m integrated_energy.train --data data
```

默认正式训练配置为 `total_episodes=2000`、`batch_episodes=8`，对应 250 次 PPO 更新。

训练结束后或训练过程中，可以直接在服务器上从 CSV 日志生成静态 PNG，不依赖浏览器：

```text
python -m integrated_energy.plot_training outputs/mappo_YYYYMMDD_HHMMSS
```

默认图片写入对应运行目录的 `figures/`，也可使用 `--output-dir` 指定位置。生成的图片可通过 `scp` 或压缩包直接下载。

Episode 曲线不绘制逐回合原始线和滑动平均线，而是每 8 个 Episode 汇总为一个均值记录点；2,000 回合对应 250 个训练记录点。完整逐回合数据仍保留在 `logs/episodes.csv`。

所有文件均包含 2024 年 8784 个小时记录，建筑与天气按相同行号对齐。建筑文件通过 `CITY_CONFIG` 的建筑遍历顺序映射：

- `residential_1.csv` → `residential_building_1`
- `residential_2.csv` → `residential_building_2`
- `independent_commercial.csv` → `independent_commercial`
- `street_commercial.csv` → `street_commercial`
- `small_office_building.csv` → `small_office_building`
- `medium_office_building.csv` → `medium_office_building`

数据在训练开始时一次性加载。前 80% 用于训练，后 20% 用于评估；每个训练 Episode 从训练区随机抽取连续 169 条记录，前 168 条执行 168 次交互，第 169 条只用于最后一步的下一状态观测。窗口随机数使用独立生成器并由训练种子控制，也支持通过指定 `start_index` 固定窗口。

`non_shiftable_load` 直接作为 kW 不可调节电负荷，`dhw_demand` 直接作为 kWh_th 热水需求。`indoor_dry_bulb_temperature` 只用于 Episode 初始室内温度，不逐步覆盖 HVAC 热模型；`occupant_count` 保留在数据集中但暂不参与物理计算。建筑热模型的 `solar_heat_gain` 当前保持为 0。

训练运行目录位于 `outputs/mappo_<时间>/`，包含 `config.json`、TensorBoard 日志、每批检查点和以下完整记录：

- `logs/episodes.csv`：每个 Episode 一行，包含实际起止时间、系统及建筑/社区组成本；
- `logs/episode_agent_costs.csv`：每个 Episode 的 6 个建筑和 3 个社区智能体各一行；
- `logs/updates.csv`：每次 PPO 更新一行；
- `evaluation/evaluation_agents.csv`：固定 168 小时测试中每小时的 9 个智能体状态，共 1512 行；
- `evaluation/evaluation_city.csv`：固定 168 小时测试中的城市购电、购电归一化参考值、外送和弃电状态，共 168 行；
- `evaluation/evaluation_summary.json`：成本、电网、舒适度、热水、光伏和储能汇总。

同一份评估摘要仍会写入 `outputs/evaluation/<运行目录名>.json`，以兼容现有分析脚本。

正式训练完成后可独立生成全部实验结果图，绘图过程不会重新训练模型：

```text
python -m integrated_energy.plot_results --run-dir outputs/mappo_<时间>
```

脚本读取该运行目录中的训练 CSV 和确定性评估 CSV/JSON，在
`plots/training/`、`plots/agent_costs/` 和 `plots/evaluation/` 下生成图片，
并写出 `plots/index.md`、`plots/index.json` 和 `plots/run_metadata.json`。
`plot_training` 的基础图片使用 180 DPI；`plot_results` 的完整图组使用 320 DPI。完整图组绘图时，训练 Episode 每 20 回合取该区间最后一个实际点，50 回合滑动平均使用全部原始 Episode，PPO 诊断每 5 次 Update 取最后一个实际点。

从检查点继续训练：

```text
python -m integrated_energy.train --data data --resume outputs/mappo_<时间>/checkpoints/latest.pt
```

检查点保存训练数据的 SHA-256。摘要按字段名称排序，并包含规范化的数据类型、数组形状和实际内容；不包含文件路径或 CSV 元数据。因此相同数据移动到不同路径后仍可继续恢复，实际数据内容不同会拒绝恢复。缺少摘要的旧检查点不支持安全断点续训。

## 电力网络、DHW 分配与资源接口

`network/electricity.py` 提供 `ElectricBus`、`ElectricLine`、`ElectricTransformer` 和 `ElectricityNetwork`。`City` 自动建立 1 个城市母线、3 个社区高压母线、3 个社区低压母线和 6 个建筑母线，共 13 个电母线；同时建立 9 条线路和 3 台变压器。

当前电网络采用径向代数聚合：

- 母线采用“注入为正、取电为负”的符号；
- 线路和变压器功率由子树净注入反向传播得到；
- 线路保存 `r_ohm`、`x_ohm` 字段，但当前配置均为 `None`，且网络计算不使用阻抗、电压或损耗；
- 10 kV 和 0.4 kV 是拓扑/额定电压元数据，不执行交流潮流；
- 建筑和社区公共负荷会产生正的无功需求估算，默认功率因数为 0.95；电池和光伏不作为无功源；
- 城市购电不设上限，城市外送受 `max_grid_export_power` 限制，当前配置为 0；
- `curtailed_export_kw_e` 表示超过外送上限的剩余功率；
- `supply_gap_kw_e` 当前固定为 0，线路容量 `p_max_kw`、电压越限、网络损耗和电力平衡残差没有实现。

`network/thermal.py` 提供社区独立的 DHW 分配总线：

- 每栋建筑的分配请求为 `动作 × 公共水箱最大放热功率 × dt_hours`；
- 映射阶段不按建筑剩余需求裁剪，因此可能产生超额供水；
- 公共水箱按所有请求之和反推放热功率并执行一步充放热；
- 当总请求超过公共水箱本步实际可用热量时，所有请求按同一比例缩减；
- 总线只接受本社区建筑，不存在 `CityDHWBus` 或社区间热水支路。

当前没有 `ElectricHeater` 组件。`ThermalStorage` 在水箱内部将实际充热功率除以 `conversion_efficiency`，形成 `electric_power_kw_e` 并计入所属建筑或社区的电力平衡；DHW 供水不进入建筑空间热平衡。

`network/resources.py` 提供 `ResourcePort`、`ResourceRegistry` 和 `ResourceAllocator`。Community/City 可登记、查询和汇总 electricity/heat/other 资源，但两者默认注册表为空，已登记资源当前不改变主物理网络平衡。`ResourceAllocator` 在总请求超过容量时会把全部实际分配置为 0，并返回未满足量；主 DHW 分配使用 `CommunityDHWBus` 的比例缩减逻辑，不调用该通用分配器。

单步顺序为：建筑本地水箱执行充放热并计算本地供水和剩余需求 → 社区智能体给出逐建筑分配请求 → 公共水箱执行充热和由总请求反推的放热 → 总线依据实际可用热量按比例分配 → 回写建筑社区供水和未满足量 → 执行社区公共设备并汇总建筑、社区和城市电力平衡。
