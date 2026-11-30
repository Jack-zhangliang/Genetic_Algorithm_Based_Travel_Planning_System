# 深圳旅游行程规划系统

## 运行方法（Windows / VS Code）

1. 解压项目并在 VS Code 中打开 `Travel_Planner_Final` 文件夹。
2. 在终端执行：

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## 当前业务范围

- 起点：`出发口岸`、`对外交通枢纽`
- 目的地：`景点游玩`、`购物消费`
- 其他 activity_type 不参与地点筛选和路线规划。
- `nodes.csv`、`edges.csv`、`ratings.csv` 仅读取，不会被程序写入或修改。

## 地点筛选偏好

- 好评优先：仅使用 `overall_rating` 作为抽样权重，综合评分越高，被抽中的概率越大。
- 评论数优先：仅使用 `comment_num` 作为抽样权重，评论数量越多，被抽中的概率越大；使用 log1p 压缩极端评论量差异。
- 两种模式都使用不放回的加权随机抽样，不是固定选择排名前 N 名。

## 页面调整

- 每天游览地点数量改为明确选择 3 个或 4 个。
- 遗传算法设置收纳在“详细设置”中。
- 游览地点建议只显示地点名称，并以多列方式排布。
- 最优路线显示为：起点 → 各游览地点 → 返回同一起点。
- 路线 UID 和各路段交通信息收纳在折叠区域中。

## 遗传算法

沿用参考 TSP 程序的核心机制：
- 固定起点，染色体仅编码目的地访问顺序
- 逆目标值适应度与轮盘赌父代选择
- 精英保留（Elitism）
- 顺序保持交叉（Order-preserving Crossover）
- 交换变异（Swap Mutation）

对于每一段有向路线：
- 价格优先：选择 `price_yuan` 最低的交通选项
- 时间优先：选择 `duration_s` 最低的交通选项

再由遗传算法优化所有目的地的闭环访问顺序。
