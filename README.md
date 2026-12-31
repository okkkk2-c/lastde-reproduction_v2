# Lastde 与 Lastde++ 的 AI 生成文本检测复现

人工智能应用专题课程项目。我们使用论文作者发布的数据和代码，复现了 4 组白盒实验与 5 组黑盒实验，并考察评分模型、采样次数和误报率对检测结果的影响。

[查看 9 组实验的完整结果](results/course_evidence/official_subset_all.csv) · [阅读实验记录](docs/COURSE_REPRODUCTION_FOLLOWUP.md) · [查看原论文](https://arxiv.org/abs/2410.06072)

## 主实验结果

每组包含 150 对人类文本与模型生成文本。下表列出 Lastde++ 的 AUROC，按百分比展示。完整结果表保留了原始小数，并列出 Lastde 和 Fast-DetectGPT 的结果，共 27 条记录。

| 检测设置 | 数据集 | 生成模型 | 评分模型 | Lastde++ AUROC |
| --- | --- | --- | --- | ---: |
| 白盒 | XSum | GPT-2 XL | GPT-2 XL | 99.35% |
| 白盒 | SQuAD | GPT-2 XL | GPT-2 XL | 99.96% |
| 白盒 | XSum | OPT-2.7B | OPT-2.7B | 98.34% |
| 白盒 | SQuAD | OPT-2.7B | OPT-2.7B | 99.97% |
| 黑盒 | XSum | GPT-2 XL | GPT-J-6B | 88.67% |
| 黑盒 | XSum | GPT-4 Turbo | GPT-J-6B | 83.65% |
| 黑盒 | XSum | OPT-2.7B | GPT-J-6B | 91.44% |
| 黑盒 | Reddit | GPT-2 XL | GPT-J-6B | 97.17% |
| 黑盒 | Reddit | OPT-2.7B | GPT-J-6B | 93.92% |

在 XSum 上，GPT-2 XL 生成的文本由原模型评分时，AUROC 为 99.35%。改用 GPT-J-6B 评分后，AUROC 降至 88.67%。这一差异说明，解读检测结果时需要同时关注生成模型和评分模型。

本次复现选取了论文中的代表性设置。完整的 12 模型实验矩阵、全部高计算成本基线和完整的风格模仿实验仍在本次复现范围之外。

## 图表与补充实验

| 研究问题 | 可核查的结果 |
| --- | --- |
| 论文图 1 的得分分布能否复现？ | [FP32 复现图](results/course_evidence/S1_full_fp32/figure1.png) · [数值摘要](results/course_evidence/S1_full_fp32/summary.json) |
| 尺度变化如何影响多样性熵？ | [多尺度曲线](results/course_evidence/S2_multiscale_entropy/multiscale_entropy.png) |
| Lastde++ 如何改变 SQuAD 得分分布？ | [两种方法的分布对比](results/course_evidence/S4_squad_score_distributions/squad_lastde_vs_lastdepp.png) |
| 增加对照样本能否提高 AUROC？ | [XSum 采样曲线](results/course_evidence/S6_opt27_xsum_sampling/sampling_vs_auroc.png) |
| 混合两种模型的续写后，检测表现如何？ | [WritingPrompts 混合文本实验](results/course_evidence/S16_writing_mixture/summary.csv) |
| 限制误报后能检出多少生成文本？ | [白盒低误报率实验](results/course_evidence/S17_low_fpr_whitebox/summary.csv) |

## 运行与复核

### 在本地验证核心公式

安装 Python 和 NumPy 即可运行以下测试，无需 GPU 或模型权重。测试检查 [核心计算代码](src/lastde/core.py)，成功时输出 `ALL CORE CHECKS PASSED`。

```bash
git clone https://github.com/okkkk2-c/lastde-reproduction_v2.git
cd lastde-reproduction_v2
python -m pip install "numpy>=1.26"
python scripts/smoke_test.py
```

### 在 GPU 环境中复现九组主实验

1. 按[复现实验记录](docs/COURSE_REPRODUCTION_FOLLOWUP.md)将论文作者的仓库放入项目根目录下的 `Lastde_Detector/`，使用提交 `ead6939e0e9382f9ce5aa1b33b936ee6c4e0605d`。
2. 准备支持 CUDA 的 PyTorch 环境，安装[项目依赖](requirements.txt)、Matplotlib 和 scikit-learn。将模型放在 `/pretrain_models/` 下，目录名分别为 `gpt2-xl`、`opt-2.7b` 和 `gpt-j-6b`，也可使用符号链接。
3. 在项目根目录预览黑盒任务，确认路径后运行全部九组实验。

```bash
python scripts/run_official_subset.py --scope black --dry-run
python scripts/run_official_subset.py --scope all
```

[主实验脚本](scripts/run_official_subset.py)会复用已有结果并检查每类样本数。新结果默认写入 `reproduction/results/`，可与仓库中 [results/course_evidence/](results/course_evidence/) 的存档对照。

### 扩展实验

[批量运行脚本](scripts/run_matrix.py)根据[模型配置](models.yaml)、[数据集配置](datasets.yaml)和[实验配置](experiments.yaml)生成任务。用以下命令预览 GPT-2 白盒任务。其他模型和显存规划见[实验矩阵](docs/EXPERIMENT_MATRIX.md)与[云端运行指南](docs/AUTODL_RUNBOOK.md)。

```bash
python scripts/run_matrix.py --phase white_box_main --models gpt2 --dry-run
```

## 复现部分的汇报资料

[中文幻灯片](presentations/Lastde-Reproduction-ZH.pptx) · [英文幻灯片](presentations/Lastde-Reproduction-EN.pptx) · [中文逐页讲稿](presentations/Lastde-Speaker-Guide-ZH.md) · [图文讲稿 PDF](presentations/Lastde-Speaker-Guide-ZH.pdf)

讲稿前 25 页与本目录中的复现幻灯片一一对应。第 26 页提供 8 分钟和 12 分钟两种讲解安排，第 27 页解释关键公式。
