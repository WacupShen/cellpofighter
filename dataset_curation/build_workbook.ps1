$ErrorActionPreference = "Stop"

$dir      = "F:\2026_MesoQPI\image\dataset_curation"
$specPath = Join-Path $dir "template_spec.json"
$xlsxPath = Join-Path $dir "全模态细胞分割数据集收集与子域配额登记表.xlsx"
$pdfPath  = Join-Path $dir "preview_workbook.pdf"

$spec = Get-Content -Path $specPath -Raw -Encoding UTF8 | ConvertFrom-Json

function Rgb([int]$r, [int]$g, [int]$b) {
    return [int]($r + ($g * 256) + ($b * 65536))
}

function ColName([int]$idx) {
    $name = ""
    while ($idx -gt 0) {
        $mod = ($idx - 1) % 26
        $name = [char](65 + $mod) + $name
        $idx = [int][math]::Floor(($idx - $mod) / 26)
    }
    return $name
}

function ApplyBorders($range, [int]$colorBgr) {
    foreach ($edge in @(7, 8, 9, 10, 11, 12)) {
        $b = $range.Borders.Item($edge)
        $b.LineStyle = 1
        $b.Weight = 2
        $b.Color = $colorBgr
    }
}

function AddCountCF($range) {
    $c0 = $range.FormatConditions.Add(1, 3, "0")
    $c0.Interior.Color = Rgb 250 219 216
    $c0.Font.Color     = Rgb 146 43 33
    $c0.Font.Bold      = $true

    $c1 = $range.FormatConditions.Add(1, 3, "1")
    $c1.Interior.Color = Rgb 252 243 207
    $c1.Font.Color     = Rgb 154 125 10
    $c1.Font.Bold      = $true

    $c2 = $range.FormatConditions.Add(1, 7, "2")
    $c2.Interior.Color = Rgb 212 239 223
    $c2.Font.Color     = Rgb 30 132 73
    $c2.Font.Bold      = $true
}

$NAVY      = Rgb 21 53 74
$SLATE     = Rgb 44 82 110
$WHITE     = Rgb 255 255 255
$TEXT      = Rgb 38 52 65
$ALT_ROW   = Rgb 245 248 250
$BORDER    = Rgb 200 214 224
$TOTAL_BG  = Rgb 230 240 248
$YELLOW_IN = Rgb 255 249 219
$AMBER_BG  = Rgb 252 243 207
$AMBER_FG  = Rgb 154 125 10

$excel = $null
$wb    = $null
try {
    if (Test-Path $xlsxPath) { Remove-Item $xlsxPath -Force }
    if (Test-Path $pdfPath)  { Remove-Item $pdfPath  -Force }

    $excel = New-Object -ComObject Excel.Application
    $excel.Visible = $false
    $excel.DisplayAlerts = $false
    $excel.ScreenUpdating = $false

    $wb = $excel.Workbooks.Add()
    while ($wb.Worksheets.Count -lt 5) {
        [void]$wb.Worksheets.Add([Type]::Missing, $wb.Worksheets.Item($wb.Worksheets.Count))
    }

    $ws1 = $wb.Worksheets.Item(1); $ws1.Name = "1_子域登记表"
    $ws2 = $wb.Worksheets.Item(2); $ws2.Name = "2_缺口覆盖矩阵"
    $ws3 = $wb.Worksheets.Item(3); $ws3.Name = "3_模态与数据集细胞量"
    $ws4 = $wb.Worksheets.Item(4); $ws4.Name = "4_配额与规范"
    $ws5 = $wb.Worksheets.Item(5); $ws5.Name = "5_下拉选项字典"

    foreach ($ws in @($ws1, $ws2, $ws3, $ws4, $ws5)) {
        $ws.Cells.Font.Name = "Microsoft YaHei UI"
        $ws.Cells.Font.Size = 9.5
        $ws.Cells.Font.Color = $TEXT
    }

    # ── Sheet 5: Dropdown dictionary ──
    $ws5.Cells.Item(1, 1).Value2 = "下拉选项字典（供 1_子域登记表 数据验证引用，勿删）"
    $ws5.Cells.Item(1, 1).Font.Bold = $true
    $ws5.Cells.Item(1, 1).Font.Color = $NAVY

    $ddMap = @{}
    for ($k = 0; $k -lt $spec.dropdowns.Count; $k++) {
        $dd = $spec.dropdowns[$k]
        $colIdx = $k + 1
        $cLetter = ColName $colIdx
        $hdrCell = $ws5.Cells.Item(2, $colIdx)
        $hdrCell.Value2 = [string]$dd.title
        $hdrCell.Interior.Color = $NAVY
        $hdrCell.Font.Color = $WHITE
        $hdrCell.Font.Bold = $true
        $items = @($dd.items)
        for ($r = 0; $r -lt $items.Count; $r++) {
            $ws5.Cells.Item(3 + $r, $colIdx).Value2 = [string]$items[$r]
        }
        $endRow = 2 + $items.Count
        $ddMap[[string]$dd.col_letter] = "='5_下拉选项字典'!`$$cLetter`$3:`$$cLetter`$$endRow"
        $ws5.Columns.Item($colIdx).ColumnWidth = 24
    }

    # ── Sheet 4: Quota Control Panel + SOP + Channels ──
    $ws4.Cells.Item(1, 1).Value2 = "全模态通用细胞分割模型 — 子域配额控制台、采样/标注 SOP 与找图渠道"
    $ws4.Cells.Item(1, 1).Font.Size = 14
    $ws4.Cells.Item(1, 1).Font.Bold = $true
    $ws4.Cells.Item(1, 1).Font.Color = $NAVY

    $ws4.Cells.Item(2, 1).Value2 = "使用说明：等第一步 25–800 倍增学习曲线结果出来后，只需修改下方黄色高亮单元格 C5 / C6，表 1 与表 3 的目标细胞数与模态占比全部自动更新。"
    $ws4.Cells.Item(2, 1).Font.Color = Rgb 146 43 33
    $ws4.Cells.Item(2, 1).Font.Bold = $true

    $qHeaders = @("难度档", "适用场景描述", "单子域目标细胞数(可改)", "最少视野 / ROI数(可改)", "备注")
    for ($j = 0; $j -lt $qHeaders.Count; $j++) {
        $c = $ws4.Cells.Item(4, $j + 1)
        $c.Value2 = $qHeaders[$j]
        $c.Interior.Color = $NAVY
        $c.Font.Color = $WHITE
        $c.Font.Bold = $true
        $c.HorizontalAlignment = -4108
    }
    $ws4.Cells.Item(5, 1).Value2 = "简单档(N1)"
    $ws4.Cells.Item(5, 2).Value2 = "规则圆/悬浮/酵母、细胞核(DAPI/BBBC038等)、高对比度少粘连"
    $ws4.Cells.Item(5, 3).Value2 = 100
    $ws4.Cells.Item(5, 4).Value2 = ">= 5–8 视野"
    $ws4.Cells.Item(5, 5).Value2 = "当前为占位初值，待 25–800 学习曲线出炉后定稿"

    $ws4.Cells.Item(6, 1).Value2 = "复杂档(N2)"
    $ws4.Cells.Item(6, 2).Value2 = "铺展贴壁、细长突起/细菌、组织级强聚团/H&E、低对比度(QPI/ODT/PhC/DIC)"
    $ws4.Cells.Item(6, 3).Value2 = 300
    $ws4.Cells.Item(6, 4).Value2 = ">= 8–15 视野/ROI"
    $ws4.Cells.Item(6, 5).Value2 = "高密图必须裁多个不同视野 ROI 凑够，禁止单图包场"

    $ws4.Range("C5:D6").Interior.Color = $YELLOW_IN
    $ws4.Range("C5:D6").Font.Bold = $true
    $ws4.Range("C5:D6").HorizontalAlignment = -4108
    ApplyBorders $ws4.Range("A4:E6") $BORDER

    $ws4.Cells.Item(8, 1).Value2 = "人工筛选、抽样与统一标注规范 (SOP)"
    $ws4.Cells.Item(8, 1).Font.Size = 11.5
    $ws4.Cells.Item(8, 1).Font.Bold = $true
    $ws4.Cells.Item(8, 1).Font.Color = $NAVY
    $sopHdr = @("规范条目", "执行要求")
    for ($j = 0; $j -lt 2; $j++) {
        $c = $ws4.Cells.Item(9, $j + 1)
        $c.Value2 = $sopHdr[$j]
        $c.Interior.Color = $SLATE
        $c.Font.Color = $WHITE
        $c.Font.Bold = $true
    }
    $ws4.Range("B9:E9").Merge()
    for ($i = 0; $i -lt $spec.sop_rows.Count; $i++) {
        $r = 10 + $i
        $ws4.Cells.Item($r, 1).Value2 = [string]$spec.sop_rows[$i][0]
        $ws4.Cells.Item($r, 1).Font.Bold = $true
        $ws4.Range("B${r}:E${r}").Merge()
        $ws4.Cells.Item($r, 2).Value2 = [string]$spec.sop_rows[$i][1]
        if ($i % 2 -eq 1) { $ws4.Range("A${r}:E${r}").Interior.Color = $ALT_ROW }
    }
    ApplyBorders $ws4.Range("A9:E15") $BORDER

    $ws4.Cells.Item(17, 1).Value2 = "推荐全模态公开数据集查找渠道"
    $ws4.Cells.Item(17, 1).Font.Size = 11.5
    $ws4.Cells.Item(17, 1).Font.Bold = $true
    $ws4.Cells.Item(17, 1).Font.Color = $NAVY
    $chHdr = @("平台 / 资源", "检索入口 / 网址", "重点目标模态", "特点与入库注意")
    for ($j = 0; $j -lt 4; $j++) {
        $c = $ws4.Cells.Item(18, $j + 1)
        $c.Value2 = $chHdr[$j]
        $c.Interior.Color = $SLATE
        $c.Font.Color = $WHITE
        $c.Font.Bold = $true
    }
    $ws4.Range("D18:E18").Merge()
    for ($i = 0; $i -lt $spec.channel_rows.Count; $i++) {
        $r = 19 + $i
        $ws4.Cells.Item($r, 1).Value2 = [string]$spec.channel_rows[$i][0]
        $ws4.Cells.Item($r, 1).Font.Bold = $true
        $ws4.Cells.Item($r, 2).Value2 = [string]$spec.channel_rows[$i][1]
        $ws4.Cells.Item($r, 3).Value2 = [string]$spec.channel_rows[$i][2]
        $ws4.Range("D${r}:E${r}").Merge()
        $ws4.Cells.Item($r, 4).Value2 = [string]$spec.channel_rows[$i][3]
        if ($i % 2 -eq 1) { $ws4.Range("A${r}:E${r}").Interior.Color = $ALT_ROW }
    }
    ApplyBorders $ws4.Range("A18:E26") $BORDER
    $ws4.Columns.Item(1).ColumnWidth = 32
    $ws4.Columns.Item(2).ColumnWidth = 42
    $ws4.Columns.Item(3).ColumnWidth = 30
    $ws4.Columns.Item(4).ColumnWidth = 24
    $ws4.Columns.Item(5).ColumnWidth = 36
    $ws4.Range("A5:E26").WrapText = $true
    $ws4.Range("A5:E26").VerticalAlignment = -4108
    $ws4.Rows.Item("5:6").RowHeight = 32
    $ws4.Rows.Item("10:26").RowHeight = 32

    # ── Sheet 1: Sub-domain Registry Table (Cols A..AB = 28 cols) ──
    $maxRow = [int]$spec.max_data_row
    $nCols  = $spec.headers.Count
    for ($j = 0; $j -lt $nCols; $j++) {
        $c = $ws1.Cells.Item(1, $j + 1)
        $c.Value2 = [string]$spec.headers[$j]
        $c.Interior.Color = $NAVY
        $c.Font.Color = $WHITE
        $c.Font.Bold = $true
        $c.HorizontalAlignment = -4108
        $c.VerticalAlignment = -4108
        $c.WrapText = $true
        $ws1.Columns.Item($j + 1).ColumnWidth = [double]$spec.col_widths[$j]
    }
    $ws1.Rows.Item(1).RowHeight = 32

    $rows = @($spec.baseline_rows)
    $lastPop = $rows.Count + 1
    $ws1.Rows.Item("2:${lastPop}").RowHeight = 28
    $nextRow = $lastPop + 1
    $ws1.Rows.Item("${nextRow}:${maxRow}").RowHeight = 22

    # Formula cols: W(23)=目标标注细胞数, X(24)=占本模态目标比, Z(26)=最少视野/ROI数
    for ($i = 0; $i -lt $rows.Count; $i++) {
        $r = $i + 2
        $rec = $rows[$i]
        for ($j = 0; $j -lt $nCols; $j++) {
            $hName = [string]$spec.headers[$j]
            if ($j -eq 22 -or $j -eq 23 -or $j -eq 25) { continue }
            $val = $rec.$hName
            if ($null -eq $val -or ($val -is [string] -and $val -eq "")) { continue }
            $cell = $ws1.Cells.Item($r, $j + 1)
            if ($val -is [decimal] -or $val -is [double] -or $val -is [int] -or $val -is [long]) {
                $cell.Value2 = [double]$val
            } else {
                $cell.Value2 = [string]$val
            }
        }
        if ($i % 2 -eq 1) {
            $ws1.Range("A${r}:AB${r}").Interior.Color = $ALT_ROW
        }
    }

    for ($r = 2; $r -le $maxRow; $r++) {
        # Col P (16): diam
        $ws1.Cells.Item($r, 16).HorizontalAlignment = -4108
        # Col V (22): raw cells
        $ws1.Cells.Item($r, 22).NumberFormat = "#,##0"
        $ws1.Cells.Item($r, 22).HorizontalAlignment = -4108
        # Col W (23): target cells
        $cW = $ws1.Cells.Item($r, 23)
        $cW.Formula = "=IF(S${r}=`"训练子域 (Train)`",IF(T${r}=`"简单档(N1)`",'4_配额与规范'!`$C`$5,IF(T${r}=`"复杂档(N2)`",'4_配额与规范'!`$C`$6,`"`")),`"`")"
        $cW.NumberFormat = "#,##0"
        $cW.HorizontalAlignment = -4108
        # Col X (24): share within modality (Col G = 成像模态)
        $cX = $ws1.Cells.Item($r, 24)
        $cX.Formula = "=IF(W${r}=`"`",`"`",IF(SUMIFS(`$W`$2:`$W`$${maxRow},`$G`$2:`$G`$${maxRow},G${r})=0,`"`",W${r}/SUMIFS(`$W`$2:`$W`$${maxRow},`$G`$2:`$G`$${maxRow},G${r})))"
        $cX.NumberFormat = "0.0%"
        $cX.HorizontalAlignment = -4108
        # Col Y (25): completed cells
        $ws1.Cells.Item($r, 25).NumberFormat = "#,##0"
        $ws1.Cells.Item($r, 25).HorizontalAlignment = -4108
        # Col Z (26): min ROIs
        $cZ = $ws1.Cells.Item($r, 26)
        $cZ.Formula = "=IF(S${r}=`"训练子域 (Train)`",IF(T${r}=`"简单档(N1)`",'4_配额与规范'!`$D`$5,IF(T${r}=`"复杂档(N2)`",'4_配额与规范'!`$D`$6,`"`")),`"`")"
        $cZ.HorizontalAlignment = -4108
    }

    foreach ($colLetter in $ddMap.Keys) {
        $rng = $ws1.Range("${colLetter}2:${colLetter}${maxRow}")
        $rng.Validation.Delete()
        $rng.Validation.Add(3, 1, 1, $ddMap[$colLetter])
        $rng.Validation.IgnoreBlank = $true
        $rng.Validation.InCellDropdown = $true
    }

    ApplyBorders $ws1.Range("A1:AB${maxRow}") $BORDER
    $ws1.Range("A1:AB${maxRow}").VerticalAlignment = -4108
    $ws1.Range("A2:AB${maxRow}").WrapText = $true
    $ws1.Range("A1:AB1").AutoFilter() | Out-Null

    $ws1.Activate()
    $excel.ActiveWindow.SplitRow = 1
    $excel.ActiveWindow.FreezePanes = $true

    # ── Sheet 2: Live 16-Modality Gap Coverage Matrix (Rows 2..200) ──
    $ws2.Cells.Item(1, 1).Value2 = "全模态细胞分割数据集 — 实时缺口覆盖矩阵（自动统计「1_子域登记表」第 2–200 行，共 16 个模态）"
    $ws2.Cells.Item(1, 1).Font.Size = 14
    $ws2.Cells.Item(1, 1).Font.Bold = $true
    $ws2.Cells.Item(1, 1).Font.Color = $NAVY

    $ws2.Cells.Item(2, 1).Value2 = "颜色说明：红色 = 0 (空白格)  |  黄色 = 1 (仅单源)  |  绿色 >= 2 (多源)；真OOD = Cellpose-SAM未训且留作OOD测试的独立数据源。"
    $ws2.Cells.Item(2, 1).Font.Color = Rgb 82 100 113

    $mods = @($spec.modalities)
    $nM = $mods.Count  # 16

    # Table 2A: Modality x Morphology (row 3..21)
    $ws2.Cells.Item(3, 1).Value2 = "表 A：成像模态 × 典型细胞形态（训练子域数 + OOD 测试数 + Cellpose-SAM未训真OOD数）"
    $ws2.Cells.Item(3, 1).Font.Size = 11
    $ws2.Cells.Item(3, 1).Font.Bold = $true
    $ws2.Cells.Item(3, 1).Font.Color = $NAVY

    $tAHdrs = @("成像模态") + @($spec.morphologies) + @("训练子域合计", "OOD跨源测试数", "真OOD(Cellpose未训)", "收集优先级")
    for ($j = 0; $j -lt $tAHdrs.Count; $j++) {
        $c = $ws2.Cells.Item(4, $j + 1)
        $c.Value2 = [string]$tAHdrs[$j]
        $c.Interior.Color = $NAVY
        $c.Font.Color = $WHITE
        $c.Font.Bold = $true
        $c.HorizontalAlignment = -4108
        $c.WrapText = $true
    }
    $ws2.Rows.Item(4).RowHeight = 28

    for ($i = 0; $i -lt $nM; $i++) {
        $r = 5 + $i
        $ws2.Cells.Item($r, 1).Value2 = [string]$mods[$i]
        $ws2.Cells.Item($r, 1).Font.Bold = $true
        for ($m = 0; $m -lt 4; $m++) {
            $col = ColName (2 + $m)
            $ws2.Cells.Item($r, 2 + $m).Formula = "=COUNTIFS('1_子域登记表'!`$G`$2:`$G`$${maxRow},`$A${r},'1_子域登记表'!`$I`$2:`$I`$${maxRow},${col}`$4,'1_子域登记表'!`$S`$2:`$S`$${maxRow},`"训练子域 (Train)`")"
            $ws2.Cells.Item($r, 2 + $m).HorizontalAlignment = -4108
        }
        $ws2.Cells.Item($r, 6).Formula = "=SUM(B${r}:E${r})"
        $ws2.Cells.Item($r, 6).Font.Bold = $true
        $ws2.Cells.Item($r, 6).HorizontalAlignment = -4108
        $ws2.Cells.Item($r, 7).Formula = "=COUNTIFS('1_子域登记表'!`$G`$2:`$G`$${maxRow},`$A${r},'1_子域登记表'!`$S`$2:`$S`$${maxRow},`"跨数据集测试 (OOD_Test)`")"
        $ws2.Cells.Item($r, 7).HorizontalAlignment = -4108
        $ws2.Cells.Item($r, 8).Formula = "=COUNTIFS('1_子域登记表'!`$G`$2:`$G`$${maxRow},`$A${r},'1_子域登记表'!`$S`$2:`$S`$${maxRow},`"跨数据集测试 (OOD_Test)`",'1_子域登记表'!`$L`$2:`$L`$${maxRow},`"未训(True OOD)`")"
        $ws2.Cells.Item($r, 8).HorizontalAlignment = -4108
        $ws2.Cells.Item($r, 9).Formula = "=IF(AND(F${r}=0,G${r}=0),`"P0 空白模态(待拓展)`",IF(OR(F${r}=0,G${r}=0),`"P0 急缺(缺训练或缺OOD)`",IF(F${r}<=2,`"P1 偏薄(急需扩源)`",`"P2 按格补缺`")))"
        $ws2.Cells.Item($r, 9).HorizontalAlignment = -4108
    }
    $totA = 5 + $nM  # 21
    $ws2.Cells.Item($totA, 1).Value2 = "合计"
    for ($j = 2; $j -le 8; $j++) {
        $col = ColName $j
        $ws2.Cells.Item($totA, $j).Formula = "=SUM(${col}5:${col}$($totA - 1))"
        $ws2.Cells.Item($totA, $j).HorizontalAlignment = -4108
    }
    $ws2.Cells.Item($totA, 9).Value2 = "目标：核心模态 >=2 源/格 + 真OOD"
    $ws2.Range("A${totA}:I${totA}").Interior.Color = $TOTAL_BG
    $ws2.Range("A${totA}:I${totA}").Font.Bold = $true
    ApplyBorders $ws2.Range("A4:I${totA}") $BORDER
    AddCountCF $ws2.Range("B5:E$($totA - 1)")
    AddCountCF $ws2.Range("G5:H$($totA - 1)")

    # Table 2B: Modality x Segmentation Target (row 23..41)
    $startB = $totA + 2  # 23
    $hdrB   = $startB + 1 # 24
    $ws2.Cells.Item($startB, 1).Value2 = "表 B：成像模态 × 分割目标（训练子域分布：区分全细胞 vs 细胞核 vs 细菌/植物/电镜）"
    $ws2.Cells.Item($startB, 1).Font.Size = 11
    $ws2.Cells.Item($startB, 1).Font.Bold = $true
    $ws2.Cells.Item($startB, 1).Font.Color = $NAVY
    $tBHdrs = @("成像模态") + @($spec.targets) + @("训练合计")
    for ($j = 0; $j -lt $tBHdrs.Count; $j++) {
        $c = $ws2.Cells.Item($hdrB, $j + 1)
        $c.Value2 = [string]$tBHdrs[$j]
        $c.Interior.Color = $SLATE
        $c.Font.Color = $WHITE
        $c.Font.Bold = $true
        $c.HorizontalAlignment = -4108
    }
    for ($i = 0; $i -lt $nM; $i++) {
        $r = $hdrB + 1 + $i
        $ws2.Cells.Item($r, 1).Value2 = [string]$mods[$i]
        $ws2.Cells.Item($r, 1).Font.Bold = $true
        for ($t = 0; $t -lt 5; $t++) {
            $col = ColName (2 + $t)
            $ws2.Cells.Item($r, 2 + $t).Formula = "=COUNTIFS('1_子域登记表'!`$G`$2:`$G`$${maxRow},`$A${r},'1_子域登记表'!`$H`$2:`$H`$${maxRow},${col}`$${hdrB},'1_子域登记表'!`$S`$2:`$S`$${maxRow},`"训练子域 (Train)`")"
            $ws2.Cells.Item($r, 2 + $t).HorizontalAlignment = -4108
        }
        $ws2.Cells.Item($r, 7).Formula = "=SUM(B${r}:F${r})"
        $ws2.Cells.Item($r, 7).Font.Bold = $true
        $ws2.Cells.Item($r, 7).HorizontalAlignment = -4108
    }
    $totB = $hdrB + 1 + $nM  # 41
    $ws2.Cells.Item($totB, 1).Value2 = "合计"
    for ($j = 2; $j -le 7; $j++) {
        $col = ColName $j
        $ws2.Cells.Item($totB, $j).Formula = "=SUM(${col}$($hdrB + 1):${col}$($totB - 1))"
        $ws2.Cells.Item($totB, $j).HorizontalAlignment = -4108
    }
    $ws2.Range("A${totB}:G${totB}").Interior.Color = $TOTAL_BG
    $ws2.Range("A${totB}:G${totB}").Font.Bold = $true
    ApplyBorders $ws2.Range("A${hdrB}:G${totB}") $BORDER
    AddCountCF $ws2.Range("B$($hdrB + 1):F$($totB - 1)")

    # Table 2C: Modality x Density (row 43..61)
    $startC = $totB + 2  # 43
    $hdrC   = $startC + 1 # 44
    $ws2.Cells.Item($startC, 1).Value2 = "表 C：成像模态 × 细胞密度档（训练子域分布）"
    $ws2.Cells.Item($startC, 1).Font.Size = 11
    $ws2.Cells.Item($startC, 1).Font.Bold = $true
    $ws2.Cells.Item($startC, 1).Font.Color = $NAVY
    $tCHdrs = @("成像模态") + @($spec.densities) + @("训练合计")
    for ($j = 0; $j -lt $tCHdrs.Count; $j++) {
        $c = $ws2.Cells.Item($hdrC, $j + 1)
        $c.Value2 = [string]$tCHdrs[$j]
        $c.Interior.Color = $SLATE
        $c.Font.Color = $WHITE
        $c.Font.Bold = $true
        $c.HorizontalAlignment = -4108
    }
    for ($i = 0; $i -lt $nM; $i++) {
        $r = $hdrC + 1 + $i
        $ws2.Cells.Item($r, 1).Value2 = [string]$mods[$i]
        $ws2.Cells.Item($r, 1).Font.Bold = $true
        for ($d = 0; $d -lt 3; $d++) {
            $col = ColName (2 + $d)
            $ws2.Cells.Item($r, 2 + $d).Formula = "=COUNTIFS('1_子域登记表'!`$G`$2:`$G`$${maxRow},`$A${r},'1_子域登记表'!`$J`$2:`$J`$${maxRow},${col}`$${hdrC},'1_子域登记表'!`$S`$2:`$S`$${maxRow},`"训练子域 (Train)`")"
            $ws2.Cells.Item($r, 2 + $d).HorizontalAlignment = -4108
        }
        $ws2.Cells.Item($r, 5).Formula = "=SUM(B${r}:D${r})"
        $ws2.Cells.Item($r, 5).Font.Bold = $true
        $ws2.Cells.Item($r, 5).HorizontalAlignment = -4108
    }
    $totC = $hdrC + 1 + $nM  # 61
    $ws2.Cells.Item($totC, 1).Value2 = "合计"
    for ($j = 2; $j -le 5; $j++) {
        $col = ColName $j
        $ws2.Cells.Item($totC, $j).Formula = "=SUM(${col}$($hdrC + 1):${col}$($totC - 1))"
        $ws2.Cells.Item($totC, $j).HorizontalAlignment = -4108
    }
    $ws2.Range("A${totC}:E${totC}").Interior.Color = $TOTAL_BG
    $ws2.Range("A${totC}:E${totC}").Font.Bold = $true
    ApplyBorders $ws2.Range("A${hdrC}:E${totC}") $BORDER
    AddCountCF $ws2.Range("B$($hdrC + 1):D$($totC - 1)")

    # Table 2D: Modality x Pixel Scale (row 63..81)
    $startD = $totC + 2  # 63
    $hdrD   = $startD + 1 # 64
    $ws2.Cells.Item($startD, 1).Value2 = "表 D：成像模态 × 像素尺度档（训练子域分布）"
    $ws2.Cells.Item($startD, 1).Font.Size = 11
    $ws2.Cells.Item($startD, 1).Font.Bold = $true
    $ws2.Cells.Item($startD, 1).Font.Color = $NAVY
    $tDHdrs = @("成像模态") + @($spec.scales) + @("训练合计")
    for ($j = 0; $j -lt $tDHdrs.Count; $j++) {
        $c = $ws2.Cells.Item($hdrD, $j + 1)
        $c.Value2 = [string]$tDHdrs[$j]
        $c.Interior.Color = $SLATE
        $c.Font.Color = $WHITE
        $c.Font.Bold = $true
        $c.HorizontalAlignment = -4108
    }
    for ($i = 0; $i -lt $nM; $i++) {
        $r = $hdrD + 1 + $i
        $ws2.Cells.Item($r, 1).Value2 = [string]$mods[$i]
        $ws2.Cells.Item($r, 1).Font.Bold = $true
        for ($s = 0; $s -lt 5; $s++) {
            $col = ColName (2 + $s)
            $ws2.Cells.Item($r, 2 + $s).Formula = "=COUNTIFS('1_子域登记表'!`$G`$2:`$G`$${maxRow},`$A${r},'1_子域登记表'!`$K`$2:`$K`$${maxRow},${col}`$${hdrD},'1_子域登记表'!`$S`$2:`$S`$${maxRow},`"训练子域 (Train)`")"
            $ws2.Cells.Item($r, 2 + $s).HorizontalAlignment = -4108
        }
        $ws2.Cells.Item($r, 7).Formula = "=SUM(B${r}:F${r})"
        $ws2.Cells.Item($r, 7).Font.Bold = $true
        $ws2.Cells.Item($r, 7).HorizontalAlignment = -4108
    }
    $totD = $hdrD + 1 + $nM  # 81
    $ws2.Cells.Item($totD, 1).Value2 = "合计"
    for ($j = 2; $j -le 7; $j++) {
        $col = ColName $j
        $ws2.Cells.Item($totD, $j).Formula = "=SUM(${col}$($hdrD + 1):${col}$($totD - 1))"
        $ws2.Cells.Item($totD, $j).HorizontalAlignment = -4108
    }
    $ws2.Range("A${totD}:G${totD}").Interior.Color = $TOTAL_BG
    $ws2.Range("A${totD}:G${totD}").Font.Bold = $true
    ApplyBorders $ws2.Range("A${hdrD}:G${totD}") $BORDER
    AddCountCF $ws2.Range("B$($hdrD + 1):F$($totD - 1)")

    $ws2.Columns.Item(1).ColumnWidth = 22
    foreach ($j in 2..6) { $ws2.Columns.Item($j).ColumnWidth = 20 }
    $ws2.Columns.Item(7).ColumnWidth = 17
    $ws2.Columns.Item(8).ColumnWidth = 20
    $ws2.Columns.Item(9).ColumnWidth = 28

    # ── Sheet 3: Modality & Per-Dataset Cell Counts Summary ──
    $ws3.Cells.Item(1, 1).Value2 = "全模态与相同模态内不同数据集细胞数量汇总（自动联动「1_子域登记表」）"
    $ws3.Cells.Item(1, 1).Font.Size = 14
    $ws3.Cells.Item(1, 1).Font.Bold = $true
    $ws3.Cells.Item(1, 1).Font.Color = $NAVY

    $ws3.Cells.Item(2, 1).Value2 = "用途：防止单源细胞占比过高造成「假均衡」，追踪各模态计划标注总量与进度，并标出「Cellpose-SAM未训真OOD」对比基准。"
    $ws3.Cells.Item(2, 1).Font.Color = Rgb 82 100 113

    # Table 3A: By Modality (rows 3..21)
    $ws3.Cells.Item(3, 1).Value2 = "表 A：16 大成像模态细胞总量、标注进度与真 OOD 基准统计"
    $ws3.Cells.Item(3, 1).Font.Size = 11
    $ws3.Cells.Item(3, 1).Font.Bold = $true
    $ws3.Cells.Item(3, 1).Font.Color = $NAVY

    $mHdrs = @("成像模态", "训练子域数", "已知原始细胞数", "计划标注目标细胞数", "已完成标注细胞数", "标注完成率(%)", "OOD跨源测试数", "OOD已知细胞数", "真OOD(Cellpose未训)")
    for ($j = 0; $j -lt $mHdrs.Count; $j++) {
        $c = $ws3.Cells.Item(4, $j + 1)
        $c.Value2 = $mHdrs[$j]
        $c.Interior.Color = $NAVY
        $c.Font.Color = $WHITE
        $c.Font.Bold = $true
        $c.HorizontalAlignment = -4108
        $c.WrapText = $true
    }
    $ws3.Rows.Item(4).RowHeight = 28

    for ($i = 0; $i -lt $nM; $i++) {
        $r = 5 + $i
        $ws3.Cells.Item($r, 1).Value2 = [string]$mods[$i]
        $ws3.Cells.Item($r, 1).Font.Bold = $true
        $ws3.Cells.Item($r, 2).Formula = "=COUNTIFS('1_子域登记表'!`$G`$2:`$G`$${maxRow},`$A${r},'1_子域登记表'!`$S`$2:`$S`$${maxRow},`"训练子域 (Train)`")"
        $ws3.Cells.Item($r, 3).Formula = "=SUMIFS('1_子域登记表'!`$V`$2:`$V`$${maxRow},'1_子域登记表'!`$G`$2:`$G`$${maxRow},`$A${r},'1_子域登记表'!`$S`$2:`$S`$${maxRow},`"训练子域 (Train)`")"
        $ws3.Cells.Item($r, 4).Formula = "=SUMIFS('1_子域登记表'!`$W`$2:`$W`$${maxRow},'1_子域登记表'!`$G`$2:`$G`$${maxRow},`$A${r},'1_子域登记表'!`$S`$2:`$S`$${maxRow},`"训练子域 (Train)`")"
        $ws3.Cells.Item($r, 5).Formula = "=SUMIFS('1_子域登记表'!`$Y`$2:`$Y`$${maxRow},'1_子域登记表'!`$G`$2:`$G`$${maxRow},`$A${r},'1_子域登记表'!`$S`$2:`$S`$${maxRow},`"训练子域 (Train)`")"
        $ws3.Cells.Item($r, 6).Formula = "=IF(D${r}=0,0,E${r}/D${r})"
        $ws3.Cells.Item($r, 7).Formula = "=COUNTIFS('1_子域登记表'!`$G`$2:`$G`$${maxRow},`$A${r},'1_子域登记表'!`$S`$2:`$S`$${maxRow},`"跨数据集测试 (OOD_Test)`")"
        $ws3.Cells.Item($r, 8).Formula = "=SUMIFS('1_子域登记表'!`$V`$2:`$V`$${maxRow},'1_子域登记表'!`$G`$2:`$G`$${maxRow},`$A${r},'1_子域登记表'!`$S`$2:`$S`$${maxRow},`"跨数据集测试 (OOD_Test)`")"
        $ws3.Cells.Item($r, 9).Formula = "=COUNTIFS('1_子域登记表'!`$G`$2:`$G`$${maxRow},`$A${r},'1_子域登记表'!`$S`$2:`$S`$${maxRow},`"跨数据集测试 (OOD_Test)`",'1_子域登记表'!`$L`$2:`$L`$${maxRow},`"未训(True OOD)`")"
        foreach ($cc in @(2,3,4,5,7,8,9)) {
            $ws3.Cells.Item($r, $cc).NumberFormat = "#,##0"
            $ws3.Cells.Item($r, $cc).HorizontalAlignment = -4108
        }
        $ws3.Cells.Item($r, 6).NumberFormat = "0.0%"
        $ws3.Cells.Item($r, 6).HorizontalAlignment = -4108
        if ($i % 2 -eq 1) { $ws3.Range("A${r}:I${r}").Interior.Color = $ALT_ROW }
    }
    $tot3A = 5 + $nM  # 21
    $ws3.Cells.Item($tot3A, 1).Value2 = "合计"
    foreach ($cc in @(2,3,4,5,7,8,9)) {
        $col = ColName $cc
        $ws3.Cells.Item($tot3A, $cc).Formula = "=SUM(${col}5:${col}$($tot3A - 1))"
        $ws3.Cells.Item($tot3A, $cc).NumberFormat = "#,##0"
        $ws3.Cells.Item($tot3A, $cc).HorizontalAlignment = -4108
    }
    $ws3.Cells.Item($tot3A, 6).Formula = "=IF(D${tot3A}=0,0,E${tot3A}/D${tot3A})"
    $ws3.Cells.Item($tot3A, 6).NumberFormat = "0.0%"
    $ws3.Cells.Item($tot3A, 6).HorizontalAlignment = -4108
    $ws3.Range("A${tot3A}:I${tot3A}").Interior.Color = $TOTAL_BG
    $ws3.Range("A${tot3A}:I${tot3A}").Font.Bold = $true
    ApplyBorders $ws3.Range("A4:I${tot3A}") $BORDER

    # Table 3B: Per-Dataset Breakdown Linking Rows 2..80 of Sheet 1
    $start3B = $tot3A + 2  # 23
    $hdr3B   = $start3B + 1 # 24
    $ws3.Cells.Item($start3B, 1).Value2 = "表 B：同模态内各个数据集/子域细胞量、占比与 Cellpose-SAM 重叠状态明细（自动联动表 1 第 2–80 行）"
    $ws3.Cells.Item($start3B, 1).Font.Size = 11
    $ws3.Cells.Item($start3B, 1).Font.Bold = $true
    $ws3.Cells.Item($start3B, 1).Font.Color = $NAVY

    $dHdrs = @("成像模态", "子域ID", "分割目标", "Cellpose-SAM是否已训", "数据角色", "原始可用细胞数", "计划标注目标细胞数", "占本模态目标比(%)", "已完成标注细胞数")
    for ($j = 0; $j -lt $dHdrs.Count; $j++) {
        $c = $ws3.Cells.Item($hdr3B, $j + 1)
        $c.Value2 = $dHdrs[$j]
        $c.Interior.Color = $SLATE
        $c.Font.Color = $WHITE
        $c.Font.Bold = $true
        $c.HorizontalAlignment = -4108
        $c.WrapText = $true
    }
    $ws3.Rows.Item($hdr3B).RowHeight = 28

    $maxDetailSrc = 80
    for ($srcR = 2; $srcR -le $maxDetailSrc; $srcR++) {
        $dstR = $hdr3B + $srcR - 1  # srcR=2 -> dstR=25; srcR=80 -> dstR=103
        $ws3.Cells.Item($dstR, 1).Formula = "=IF('1_子域登记表'!A${srcR}=`"`",`"`",'1_子域登记表'!G${srcR})"
        $ws3.Cells.Item($dstR, 2).Formula = "=IF('1_子域登记表'!A${srcR}=`"`",`"`",'1_子域登记表'!A${srcR})"
        $ws3.Cells.Item($dstR, 3).Formula = "=IF('1_子域登记表'!A${srcR}=`"`",`"`",'1_子域登记表'!H${srcR})"
        $ws3.Cells.Item($dstR, 4).Formula = "=IF('1_子域登记表'!A${srcR}=`"`",`"`",'1_子域登记表'!L${srcR})"
        $ws3.Cells.Item($dstR, 5).Formula = "=IF('1_子域登记表'!A${srcR}=`"`",`"`",'1_子域登记表'!S${srcR})"
        $ws3.Cells.Item($dstR, 6).Formula = "=IF('1_子域登记表'!A${srcR}=`"`",`"`",IF('1_子域登记表'!V${srcR}=`"`",`"`",'1_子域登记表'!V${srcR}))"
        $ws3.Cells.Item($dstR, 7).Formula = "=IF('1_子域登记表'!A${srcR}=`"`",`"`",'1_子域登记表'!W${srcR})"
        $ws3.Cells.Item($dstR, 8).Formula = "=IF('1_子域登记表'!A${srcR}=`"`",`"`",'1_子域登记表'!X${srcR})"
        $ws3.Cells.Item($dstR, 9).Formula = "=IF('1_子域登记表'!A${srcR}=`"`",`"`",'1_子域登记表'!Y${srcR})"
        $ws3.Cells.Item($dstR, 6).NumberFormat = "#,##0"
        $ws3.Cells.Item($dstR, 7).NumberFormat = "#,##0"
        $ws3.Cells.Item($dstR, 8).NumberFormat = "0.0%"
        $ws3.Cells.Item($dstR, 9).NumberFormat = "#,##0"
        foreach ($cc in @(1,3,4,5,6,7,8,9)) { $ws3.Cells.Item($dstR, $cc).HorizontalAlignment = -4108 }
        if ($srcR % 2 -eq 1) { $ws3.Range("A${dstR}:I${dstR}").Interior.Color = $ALT_ROW }
    }
    $end3B = $hdr3B + $maxDetailSrc - 1  # 103
    $cfDom = $ws3.Range("H25:H${end3B}").FormatConditions.Add(1, 5, "0.5")
    $cfDom.Interior.Color = $AMBER_BG
    $cfDom.Font.Color = $AMBER_FG
    $cfDom.Font.Bold = $true

    ApplyBorders $ws3.Range("A${hdr3B}:I${end3B}") $BORDER
    $ws3.Columns.Item(1).ColumnWidth = 22
    $ws3.Columns.Item(2).ColumnWidth = 30
    $ws3.Columns.Item(3).ColumnWidth = 20
    $ws3.Columns.Item(4).ColumnWidth = 20
    $ws3.Columns.Item(5).ColumnWidth = 22
    $ws3.Columns.Item(6).ColumnWidth = 17
    $ws3.Columns.Item(7).ColumnWidth = 17
    $ws3.Columns.Item(8).ColumnWidth = 17
    $ws3.Columns.Item(9).ColumnWidth = 18

    # Recalculate and verify ZERO Excel formula errors
    $excel.CalculateFullRebuild()
    foreach ($ws in @($ws1, $ws2, $ws3, $ws4)) {
        $used = $ws.UsedRange
        $rMax = $used.Rows.Count
        $cMax = $used.Columns.Count
        for ($rr = 1; $rr -le $rMax; $rr++) {
            for ($cc = 1; $cc -le $cMax; $cc++) {
                $t = [string]$used.Cells.Item($rr, $cc).Text
                if ($t -match "^#(REF!|NAME\?|VALUE!|N/A|DIV/0!|NUM!)") {
                    throw "Formula error in $($ws.Name) R${rr}C${cc}: $t"
                }
            }
        }
    }

    Write-Output "=== MATRIX_A_CHECK ==="
    for ($r = 4; $r -le $totA; $r++) {
        $line = @()
        foreach ($c in 1..9) { $line += [string]$ws2.Cells.Item($r, $c).Text }
        Write-Output ($line -join " | ")
    }
    Write-Output "=== SHEET3_MODALITY_CHECK ==="
    for ($r = 4; $r -le $tot3A; $r++) {
        $line = @()
        foreach ($c in 1..9) { $line += [string]$ws3.Cells.Item($r, $c).Text }
        Write-Output ($line -join " | ")
    }

    foreach ($ws in @($ws1, $ws2, $ws3, $ws4)) {
        $ws.PageSetup.Orientation = 2
        $ws.PageSetup.Zoom = $false
        $ws.PageSetup.FitToPagesWide = 1
        $ws.PageSetup.FitToPagesTall = $false
    }
    $ws4.PageSetup.FitToPagesTall = 1

    $ws2.Activate()
    $wb.SaveAs($xlsxPath, 51)

    $ws1.PageSetup.PrintArea = "`$A`$1:`$AB`$48"
    $ws3.PageSetup.PrintArea = "`$A`$1:`$I`$71"
    $ws5.Visible = 0
    $wb.ExportAsFixedFormat(0, $pdfPath)
    $ws1.PageSetup.PrintArea = ""
    $ws3.PageSetup.PrintArea = ""
    $ws5.Visible = -1
    $wb.Save()
    Write-Output "SAVED_XLSX: $xlsxPath"
    Write-Output "SAVED_PDF:  $pdfPath"
} finally {
    if ($wb -ne $null)    { try { $wb.Close($false) } catch {} }
    if ($excel -ne $null) { try { $excel.Quit() } catch {} }
    [System.GC]::Collect()
    [System.GC]::WaitForPendingFinalizers()
}
