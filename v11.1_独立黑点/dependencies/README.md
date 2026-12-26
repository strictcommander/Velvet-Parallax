# 运行环境

使用 Linux、Python 3.13 独立虚拟环境、bubblewrap 和支持 C++17 的 g++。Python 依赖见 requirements.txt。无需神经网络权重和 GPU。新任务会重新编译暗峰极值库和投影评分库。

默认使用本次启动的虚拟环境，虚拟环境应位于工作区内。SciPy 和 pycolmap 单独安装时，用 `--software` 指定仅含这两个第三方软件包及关联动态库的目录。输出请指定独立、已存在的可写目录。
