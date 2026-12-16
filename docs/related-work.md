# 与已有工作的关系

检索日期：2026-12-16。检索方式：网页搜索若干组英文关键词，并阅读了图绘制手册中关于树绘制和三维绘制的两章。**检索范围有限**：没有系统地查遍图绘制、信息可视化的全部文献，也没有查中文文献和专利。因此下文只能说“在这次检索中没有找到”，不能说“不存在”。

## 1. 三维树可视化：锥形树（cone trees）

- Robertson, Mackinlay, Card. *Cone Trees: Animated 3D Visualizations of Hierarchical Information.* CHI 1991. https://dl.acm.org/doi/10.1145/108844.108883
- 图绘制手册“树绘制算法”一章（介绍了锥形树是二维环形布局的三维扩展：父节点在圆锥顶点，孩子均匀分布在圆锥底面的圆周上）：https://cs.brown.edu/people/rtamassi/gdhandbook/chapters/trees.pdf

关系：锥形树同样是“把树放到更高的维度（三维）里，给分支腾地方”。区别是锥形树**固定在三维**，靠把孩子排在圆周上来分散分支；主定义 A 则**每向右拐一次就新开一条坐标轴**，维度随深度增加，而且边只沿坐标轴方向。

值得注意的是，三维显示并不一定让人更容易完成任务：

- Cockburn, McKenzie. *An Evaluation of Cone Trees.* https://www.csse.canterbury.ac.nz/andrew.cockburn/papers/conesBCSHCI.pdf

该评估发现，受试者用锥形树查找数据比用普通树浏览器慢，分支越多差距越大；不过受试者主观上喜欢锥形树，觉得它对信息空间的结构“感觉”更好。这对原问题很重要：原问题关心的是“脑子里建模”，而更高维的结构最终还是要显示在二维屏幕上或想象出来。

## 2. 双曲空间中的树与双曲树浏览器

- Lamping, Rao, Pirolli. *A Focus+Context Technique Based on Hyperbolic Geometry for Visualizing Large Hierarchies.* CHI 1995. https://dl.acm.org/doi/10.1145/223904.223956
- Munzner. *H3: Laying Out Large Directed Graphs in 3D Hyperbolic Space.* IEEE InfoVis 1997. https://graphics.stanford.edu/papers/h3/
- Sarkar. *Low Distortion Delaunay Embedding of Trees in Hyperbolic Plane.* https://homepages.inf.ed.ac.uk/rsarkar/papers/HyperbolicDelaunayFull.pdf

关系：双曲空间的“周长/体积”随半径指数增长，正好容纳二叉树指数增长的节点，所以**不需要增加维度**，在双曲平面（二维）里就能给树足够的空间，并且能让树的距离失真很小（Sarkar）。这是解决“分支太多放不下”的另一条路线：改变空间的弯曲程度，而不是增加维度。本仓库没有实现双曲布局，因此没有给出数值对比。

## 3. 高维正交布局与高维嵌入

- 图绘制手册“三维绘制”一章（三维正交网格绘制：边沿坐标轴方向；三维正交点绘制要求节点度数不超过 6）：https://cglab.ca/~vida/pubs/papers/3d-revised.pdf
- 多维正交图画法的一个例子：*Multi-dimensional Orthogonal Graph Drawing with Small Boxes.* https://link.springer.com/chapter/10.1007/3-540-46648-7_32
- Harel, Koren. *Graph Drawing by High-Dimensional Embedding.* JGAA 8(2), 2004. https://jgaa.info/index.php/jgaa/article/download/paper89/2878

关系：

- 主定义 A 画出的边都沿坐标轴方向，所以它是一种**高维正交绘制**，只不过维度不是固定的 2 或 3，而是随深度增长到 D + 1。已有的高维正交图画法研究的是固定维度（常见为三维或某个固定维数）下如何减小体积、减少折点，目标与 A 不同。
- Harel 和 Koren 的思路是“先在很高的维度里布局，再用主成分分析（PCA）投影回二维”。这与“先往高维拓展，再想办法看”在大方向上相同。但他们的高维坐标是节点到若干“枢轴”节点的图上距离，不是“左孩子留在当前轴、右孩子开新轴”。本仓库也试了把 A 用 PCA 投影到二维和三维，结果见 `results/projections.csv`。

## 4. 容易混淆但不同的“按维度分支”结构

- Bentley. *Multidimensional binary search trees used for associative searching.* Communications of the ACM, 1975. https://dl.acm.org/doi/10.1145/361002.361007

k-d 树是一种在多维空间中组织数据点的二叉树，它按层轮流选用不同的坐标轴来划分空间。它的“维度”指数据本身的维度，划分轴由深度决定，与左右孩子无关。主定义 A 是给树的节点分配坐标用于展示结构，目的不同。

## 5. 与“每个分支进入新维度”最接近的地方

主定义 A 的坐标等于路径的连续段长度编码（见 `docs/definition.md` 第 3.2 节）。连续段长度编码（游程编码）本身是常见的编码方式：https://oeis.org/wiki/Run-length_encoding 。

在这次检索中，**没有找到**把“左孩子沿当前坐标轴前进、右孩子沿下一条正交坐标轴前进”作为二叉树布局规则的文献。但这不等于没有人提出过。它也可能以别的名字出现在正交图画法、格路径编码或组合数学中。因此目前的判断是：

- “用更高的维度或双曲空间给树的分支腾地方”是已有的研究方向；
- 主定义 A 这个具体的坐标规则，在有限检索中没有找到相同的记载，可以算作**对已有思路的一种具体、简单的实现**，而不能宣称是全新方法。

## 6. 小结对照表

| 做法 | 空间 | 维度数 | 分支怎样被分开 | 与主定义 A 的关系 |
|---|---|---|---|---|
| 普通平面二叉树布局 | 欧氏平面 | 2 | 横向展开，宽度随深度指数增长 | 对比基线 |
| 锥形树 | 欧氏三维 | 3 | 孩子排在圆锥底面圆周上 | 同样借助更高维度，但维度固定 |
| 双曲树浏览器、H3 | 双曲平面 / 双曲三维空间 | 2 / 3 | 双曲空间的指数增长提供空间 | 另一条路线：弯曲空间而不是加维度 |
| 高维正交图画法 | 欧氏高维 | 固定 | 边沿坐标轴，优化体积等 | A 的边也沿坐标轴，但维度随深度增长 |
| 高维嵌入后 PCA 投影 | 欧氏高维 → 二维 | 先高后低 | 高维中更容易满足布局要求 | 大方向相似，坐标定义不同 |
| 主定义 A | 欧氏空间 | D + 1 | 每次右拐启用一条新的正交轴 | 本文研究对象 |
