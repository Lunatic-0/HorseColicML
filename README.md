# Horse Colic · 二分类课程实验
两份课程笔记本分别训练逻辑回归和随机森林，绘制混淆矩阵、ROC 曲线与随机森林特征重要性图。公开版清空输出、移除本机路径，整理依赖与注释。

## 运行
从 [UCI Horse Colic](https://archive.ics.uci.edu/dataset/47/horse+colic) 下载并解压，将 horse-colic.data 放在仓库根目录。使用 Python 3.11，在该目录执行：

    python -m pip install -r requirements.txt
    python compare.py
    jupyter notebook

逻辑回归笔记本读取本地文件。随机森林笔记本通过 ucimlrepo 联网获取数据。原版两份笔记本使用不同数据入口，逻辑回归将第 24 列编码 2 作为正类，随机森林以 1 为正类，且在划分前处理缺失值，指标不宜直接比较。

## 新增对照实验
compare.py 是发布时补充的基线。固定 surgical_lesion 编码 1 为正类，排除手术记录、编号、结局和病变编码等字段。固定随机种子 42，分层划分 80% 训练集、20% 测试集。仅在训练集拟合中位数填补和标准化。类别代码暂按数值特征处理，单次划分仅用于课程演示。
