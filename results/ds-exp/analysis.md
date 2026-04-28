# DS-Exp Judge 结果分析

## 实验概况

| 项目 | 值 |
|------|-----|
| 实验名称 | `ds-exp` |
| 模型 A | `deepseek-chat` |
| 模型 B | `deepseek-reasoner` |
| Judge 模型 | `deepseek-v4-pro` |
| 任务数 | 10 |
| 种子 | 42 |

## 结果概览

原始统计中，A 胜 2 次、B 胜 4 次、平局 4 次。但这 4 个平局并不是真正的 tie，而是 judge verdict 解析失败后被默认降级成了 tie。

| 指标 | 修正前 | 修正后 |
|------|--------|--------|
| A 胜 | 2 | **4** |
| B 胜 | 4 | **6** |
| 平局 | 4 | **0** |

## Parse Error 问题

这次最主要的问题是 parse error 率过高：10 个任务里有 4 个 verdict 没有被正确解析，占比 40%。

根因是 `_parse_judgment` 只处理了 code fence 包裹的 JSON，例如：

```json
{"winner": "A", "justification": "..."}
```

但没有处理 markdown bold 包裹的情况。实际 judge 输出中出现了这种格式：

```md
**Final Answer: {"winner": "A", "justification": "..."}**
```

清理后传入 `_parse_judgment` 的文本类似：

```md
** {"winner": "A", "justification": "..."}**
```

由于首尾还残留 `**`，`json.loads` 失败，最终被降级成了 tie。

## 受影响任务

| 任务 ID | 解析结果 | 实际 verdict | 实际 winner |
|---------|----------|--------------|-------------|
| `47ef842d` | tie | A 包含 Total Current Inventory 列，并按 %OOS 排序 | **A** |
| `7ed932dd` | tie | B 的 DOI 精度、交付日期和文档完整性更好 | **B** |
| `83d10b06` | tie | A 的列位置正确，样本量计算更准确 | **A** |
| `b39a5aa7` | tie | B 正确处理 Principal Pay 拆分，并包含 119 个动态公式 | **B** |

## Judge 判断质量

整体看，judge 并不是简单扫一眼就下结论。大多数任务里都能看到它实际打开文件、读取单元格、用 openpyxl 做结构和数值对比，判断过程有一定依据。

比较可靠的判断包括：

| 任务 | Winner | 说明 |
|------|--------|------|
| `11dcc268` | A | B 遗漏了大量 SKU，差异明确 |
| `61e7b9c6` | B | 从药品准确性、去重、品牌覆盖率等角度做了对比 |
| `76418a2c` | B | 两边数据和计算基本一致，主要差异在格式，判定合理 |
| `bf68f2ad` | B | A 的核心计算逻辑有误，数值证据清楚 |
| `d7cfae6f` | A | 一方无有效产出，判断没有争议 |
| `efca245f` | A | 覆盖了产能利用率、PO 完成度和场景分析完整性 |
| `83d10b06` | A | 抓到了列位置和样本量计算两个关键点 |
| `b39a5aa7` | B | 明确量化了 Principal Pay 的 `$311,350` 差异 |

## 需要人工关注的任务

有两个任务的判断虽然不是明显错误，但依据相对弱一些。

| 任务 | 说明 |
|------|------|
| `47ef842d` | 两个 submission 的核心数据基本一致，差异主要是一列是否展示以及排序方式。judge 认为 A 更好，但需要确认 B 是否通过其他形式保留了 Total Current Inventory 信息。 |
| `7ed932dd` | 两边都有相同的系统性问题，核心 pallet counts 也一致。judge 基于 DOI 精度和交付日期选择 B，但这个差异是否足够构成明显胜出，需要再看。 |

## 其他观察

1. **judge 会实际检查文件**  
   trajectory 中包含 openpyxl 执行、单元格级别对比和文件结构检查，说明 judge 的判断不是纯文本推断。

2. **多数判断有数值证据**  
   例如 `Overscale: $1,207,125.92 vs $1,518,475.92`，这类证据对结果解释有帮助。

3. **turn 数波动较大**  
   最少 17 turns，最多 67 turns。部分任务中 judge 会反复验证同一个事实，说明检查路径还可以更收敛。

4. **rubric 有截断风险**  
   当前 `rubric_text` 在 `prompts.py:196` 被硬截断到 4000 字符。对于较长 rubric，后半部分评分标准可能丢失。

5. **弱差异场景容易被判出胜负**  
   当两个 submission 非常接近时，judge 倾向于寻找细微差异并判定 winner，而不是给 tie。

## 后续计划

### 修复 verdict 解析逻辑

在 `_parse_judgment` 中增加对 markdown bold marker 的处理：

```python
text = text.strip()

while text.startswith("**"):
    text = text[2:].strip()

while text.endswith("**"):
    text = text[:-2].strip()
```

更稳妥的做法是用正则提取第一个 JSON 对象，避免受到 markdown 包裹、前后缀文本的影响。

### 收紧 judge 输出格式

在 `JUDGE_SYSTEM_PROMPT` 的 verdict format 部分补充更明确的约束，例如：

- 不要用 `**` 包裹 JSON
- 不要在 JSON 后追加解释文字
- 最终输出只能包含一个 JSON 对象

如果 judge 模型支持 JSON mode 或 structured outputs，优先考虑在 API 层做格式约束。

### 减少 judge 的无效探索

可以在 prompt 中加入更聚焦的检查清单，例如：

1. 先确认文件是否存在、是否可打开
2. 再检查核心输出表结构
3. 再比较关键数值和公式
4. 最后根据 rubric 判断 winner

这样可以减少 judge 在同一问题上反复验证的情况。

### 明确 tie 的判定标准

建议在 prompt 中说明：当两个 submission 的核心数据、计算结果和任务完成度基本一致时，即使存在轻微格式差异，也应优先判 tie。

后续也可以考虑在 tie 结果中增加更细的类型，例如：

```json
{
  "winner": "tie",
  "tie_type": "different_but_equivalent"
}
```

### 优化 rubric 处理方式

不建议继续直接按 4000 字符硬截断。可以先清理 rubric 中的 metadata，只保留评分标准、权重和关键描述；如果仍然过长，再按权重或重要性排序后截断。

## 总结

这组结果里，judge 的判断质量整体是可用的，多数 verdict 都有文件检查和数值证据支撑。

当前最大的问题不是 judge 判断本身，而是 verdict 解析不够稳，导致 40% 的结果被错误降级为 tie。修复 parse 逻辑后，真实结果从 `A/B/tie = 2/4/4` 变为 `4/6/0`。

另外，在两个 submission 非常接近的场景下，judge 仍然偏向于判出胜负。后续需要通过 prompt 和 tie 标准，让它在弱差异场景下更谨慎。