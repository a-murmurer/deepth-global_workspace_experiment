#!/usr/bin/env python3
"""生成广播源搜索实验 Word 报告"""
import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

doc = Document()

# ── 样式设置 ──
style = doc.styles['Normal']
font = style.font
font.name = 'Microsoft YaHei'
font.size = Pt(11)
style.element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')

for level in range(1, 4):
    hs = doc.styles[f'Heading {level}']
    hs.font.name = 'Microsoft YaHei'
    hs.element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    hs.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)

output_dir = '/home/courtfolly/deepth/outputs'

# ── 封面 ──
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('\n\n\n\n')
run.font.size = Pt(36)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('广播源搜索实验报告')
run.bold = True
run.font.size = Pt(24)
run.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('基于 Jacobian Lens 的语言模型信息广播源检测')
run.font.size = Pt(14)
run.font.color.rgb = RGBColor(0x7F, 0x8C, 0x8D)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('\ndeepth — DeepSeek 意识类区域检测与干预系统\n')
run.font.size = Pt(12)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('日期: 2026年7月12日   模型: DeepSeek-V2-Lite-Chat\n')
run.font.size = Pt(11)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('作者: 朝虚 (Zhaoxu)')
run.font.size = Pt(11)

doc.add_page_break()

# ── 1. 摘要 ──
doc.add_heading('1. 摘要', level=1)
doc.add_paragraph(
    '本实验基于 Anthropic 2026 年 "Verbalizable Representations Form a Global Workspace '
    'in Language Models" 论文思想，对 DeepSeek-V2-Lite-Chat 模型进行广播源搜索。通过 VJP '
    'Jacobian Lens 计算各层的灵敏度剖面，用加法旁路广播验证 VJP norm 与广播效果的强相关性 '
    '(r = -0.89)，最终定位最优广播源为第15层 (L15)。进一步引入 SVD 加权广播过滤 J_l 矩阵中的'
    '噪声方向，将正确率损伤从简单加法的 -1.96% 降至 0.00%，同时实现排名改善 -893 至 -1506 位。'
)

# ── 2. 实验背景 ──
doc.add_heading('2. 实验背景', level=1)
doc.add_heading('2.1 全局工作区假说', level=2)
doc.add_paragraph(
    '根据 Anthropic 的研究，语言模型在处理信息时，某些中间层充当"全局工作区"——这些层接收来自前层的信息'
    '并将其广播到后层。找到这些广播源层有助于理解模型的信息流架构，并为定向操控模型行为提供入口。'
)
doc.add_heading('2.2 研究目标', level=2)
doc.add_paragraph('1. 通过 VJP Jacobian Lens 识别候选广播源层', style='List Number')
doc.add_paragraph('2. 实证验证 VJP norm 与广播效果的关联', style='List Number')
doc.add_paragraph('3. 找到最优广播源层和广播强度', style='List Number')
doc.add_paragraph('4. 探索比简单加法更精确的广播方式', style='List Number')

# ── 3. 实验方法 ──
doc.add_heading('3. 实验方法', level=1)
doc.add_heading('3.1 VJP Jacobian Lens', level=2)
doc.add_paragraph(
    '计算第 l 层残差流相对于最后一层输出的 Jacobian: J_l = ∂h_L/∂h_l ∈ R^{d×d}\n'
    '使用 Hutchinson 迹估计，通过 16 个随机方向近似 norm(J_l)。\n'
    '各层 VJP norm 剖面显示凹形分布：早期层 ~6400-7300，中间层 ~5000-5200，末层 ~2100-2800。'
)
doc.add_heading('3.2 加法旁路广播', level=2)
doc.add_paragraph(
    '对于候选源层 l_src，将其残差流输出按 α 缩放后加到所有下游目标层：\n'
    'h_new_t = h_t + α · h_l_src, ∀t > l_src'
)
doc.add_heading('3.3 SVD 加权广播', level=2)
doc.add_paragraph(
    '对 J_l 矩阵做奇异值分解 J_l = UΣV^T，用 top-k 右奇异向量构建投影矩阵 P_k = V_k V_k^T，\n'
    '将源层激活投影到 J_l 最敏感的 k 个方向上再广播，过滤噪声维度。'
)

# ── 4. 实验结果 ──
doc.add_heading('4. 实验结果', level=1)

doc.add_heading('4.1 VJP Norm × 广播效果相关性', level=2)
doc.add_paragraph(
    '在 α=0.05、简单加法条件下，VJP norm 与排名改善的 Pearson 相关系数 r = -0.8883。'
    'VJP norm 越高，排名改善越大。'
)

# 表格
table = doc.add_table(rows=4, cols=4)
table.style = 'Medium Shading 1 Accent 1'
table.alignment = WD_TABLE_ALIGNMENT.CENTER
headers = ['组别', 'Jnorm', '排名Δ', '正确率Δ']
for i, h in enumerate(headers):
    cell = table.rows[0].cells[i]
    cell.text = h
    for p in cell.paragraphs:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

data = [
    ['高 VJP (L15,L16,L2)', '5759', '-1972', '-2.34%'],
    ['中 VJP (L17,L7)', '5265', '-2041', '-2.01%'],
    ['低 VJP (L25,L26)', '3268', '-514', '-0.16%'],
]
for ri, row in enumerate(data):
    for ci, val in enumerate(row):
        cell = table.rows[ri+1].cells[ci]
        cell.text = val
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph()  # spacing

doc.add_heading('4.2 SVD 加权广播对比', level=2)
table2 = doc.add_table(rows=5, cols=4)
table2.style = 'Medium Shading 1 Accent 1'
table2.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, h in enumerate(['方法', '正确率Δ', '排名Δ', '正确率胜率']):
    cell = table2.rows[0].cells[i]
    cell.text = h
    for p in cell.paragraphs:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

svd_data = [
    ['简单加法', '-1.96%', '-1575', '基准'],
    ['SVD-k4', '-0.84%', '-405', '57% ✅'],
    ['SVD-k8', '-1.40%', '-719', '43%'],
    ['SVD-k32', '-0.56%', '-425', '57% ✅'],
]
for ri, row in enumerate(svd_data):
    for ci, val in enumerate(row):
        cell = table2.rows[ri+1].cells[ci]
        cell.text = val
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph()

doc.add_heading('4.3 L15 α 参数扫描', level=2)
table3 = doc.add_table(rows=8, cols=4)
table3.style = 'Medium Shading 1 Accent 1'
table3.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, h in enumerate(['α', '简单加法', 'SVD-k4', 'SVD-k8']):
    cell = table3.rows[0].cells[i]
    cell.text = h
    for p in cell.paragraphs:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

alpha_data = [
    ['0.005', 'Δ-1437 acc-1.96%', 'Δ-147 acc0.0%', 'Δ-245 acc0.0%'],
    ['0.01',  'Δ-1556 acc-1.96%', 'Δ-260 acc0.0%', 'Δ-296 acc0.0%'],
    ['0.02',  'Δ-2037 acc-1.96%', 'Δ-384 acc0.0%', 'Δ-728 acc0.0%'],
    ['0.05',  'Δ-1906 acc-1.96%', 'Δ-893 acc0.0% ✅', 'Δ-1506 acc0.0% ✅'],
    ['0.1',   'Δ-569 acc-3.92%',  'Δ-1444 acc-1.96%', 'Δ-2241 acc0.0%'],
    ['0.2',   'Δ+3411 acc-3.92%', 'Δ-2108 acc-1.96%', 'Δ-2487 acc0.0%'],
    ['0.5',   'Δ+51192 炸裂',     'Δ-3240 acc-1.96%', 'Δ+15279 炸裂'],
]
for ri, row in enumerate(alpha_data):
    for ci, val in enumerate(row):
        cell = table3.rows[ri+1].cells[ci]
        cell.text = val
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_page_break()

# ── 图表 ──
doc.add_heading('5. 结果图表', level=1)

charts = [
    ('VJP Norm vs 排名改善', 'vjp_norm_vs_rank.png'),
    ('简单加法 vs SVD 加权对比', 'simple_vs_svd_comparison.png'),
    ('L15 α 参数扫描曲线', 'alpha_scan_L15.png'),
    ('广播方法总览', 'broadcast_method_summary.png'),
]

for title, fname in charts:
    fpath = os.path.join(output_dir, fname)
    if os.path.exists(fpath):
        doc.add_heading(title, level=2)
        doc.add_picture(fpath, width=Inches(5.5))
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

# ── 6. 关键发现 ──
doc.add_heading('6. 关键发现', level=1)
doc.add_paragraph('1. VJP Norm 是有效的广播源指示器 (r = -0.8883)', style='List Number')
doc.add_paragraph('2. J_l 不适合直接做广播投影——灵敏度 ≠ 信息流路径', style='List Number')
doc.add_paragraph('3. SVD 投影有效过滤噪声维度，SVD-k4 最干净', style='List Number')
doc.add_paragraph('4. L15 是最优广播源——位于模型 54% 位置，可能对应"全局工作区"', style='List Number')
doc.add_paragraph('5. α=0.05 是最优强度平衡点', style='List Number')

# ── 7. 结论 ──
doc.add_heading('7. 结论', level=1)
table4 = doc.add_table(rows=6, cols=2)
table4.style = 'Light Shading Accent 1'
table4.alignment = WD_TABLE_ALIGNMENT.CENTER
conclusions = [
    ['项目', '结果'],
    ['最佳广播源', 'L15'],
    ['最佳广播方法', 'SVD-k4 加权投影'],
    ['最优 α 强度', '0.05'],
    ['正确率变化', '0.0% (保持)'],
    ['排名改善', '-893 位 (SVD-k4) / -1506 位 (SVD-k8)'],
]
for ri, row in enumerate(conclusions):
    for ci, val in enumerate(row):
        cell = table4.rows[ri].cells[ci]
        cell.text = val
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph()

# ── 已放弃方案 ──
doc.add_heading('8. 已放弃方案', level=1)
doc.add_paragraph(
    'WeightedBroadcastBypass (J_l 直接投影): 两次运行均失败。'
    '未归一化时信号完全炸裂 (rankΔ=+51192)；归一化后仍显著比简单加法差 '
    '(rankΔ=+2324 vs -1575)。根因: J_l 是灵敏度度量，不是信息流路径。'
)

# 保存
outpath = '/home/courtfolly/deepth/BROADCAST_SOURCE_REPORT.docx'
doc.save(outpath)
print(f'✅ Word 报告已生成: {outpath}')
