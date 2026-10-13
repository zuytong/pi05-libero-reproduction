$ErrorActionPreference = 'Stop'
$PiLessonRoot = [IO.Path]::GetFullPath($PSScriptRoot)
$PiStyle = @'
body{margin:0;background:#f4f6f9;color:#26364b;font:17px/1.85 "Microsoft YaHei","Segoe UI",sans-serif}
main{max-width:1120px;background:white;border:1px solid #dce4ee;border-radius:16px;margin:30px auto;padding:32px 45px}
nav{display:flex;gap:17px;flex-wrap:wrap;padding-bottom:20px;border-bottom:1px solid #dde6f0;margin-bottom:30px;font-size:15px}
a{color:#2862ad}h1{font-size:31px;line-height:1.5}h2{font-size:25px;border-bottom:1px solid #e1e8f1;padding-bottom:8px;margin-top:42px}h3{font-size:21px;margin-top:30px}
p{margin:14px 0}pre{overflow:auto;background:#f4f7fb;border:1px solid #e0e7f0;border-radius:9px;padding:18px;line-height:1.55;font-size:14px}
code{font-family:Consolas,monospace;background:#f0f4f9;border-radius:4px;padding:1px 4px;font-size:14px}pre code{padding:0;background:none}
table{display:block;overflow:auto;border-collapse:collapse;width:100%;font-size:15px;margin:20px 0}td,th{border:1px solid #dce4ef;padding:10px 12px;vertical-align:top}th{background:#f1f5fc;text-align:left}
td code{overflow-wrap:anywhere}li{margin:6px 0}img,svg{max-width:100%;height:auto}hr{border:0;border-top:2px solid #dce6f2;margin:60px 0}blockquote{border-left:4px solid #93b2d8;margin:20px 0;padding:8px 20px;background:#f4f8fe}
@media(max-width:750px){main{margin:0;padding:20px 16px;border:0;border-radius:0}h1{font-size:27px}h2{font-size:22px}}
@media print{body{background:white}main{border:0;padding:0;margin:0;max-width:none}nav{display:none}pre{white-space:pre-wrap}h2,h3{break-after:avoid}}
'@
$PiItems = @(
    @{ Output = '01_Code_Explained.html'; Sources = @('01_Control_Loop_and_Code.md', '01b_Model_Service_Code.md'); Title = 'Code reading' },
    @{ Output = '02_Failure_Analysis_Reading.html'; Sources = @('02_Failure_Analysis.md'); Title = 'Failure analysis' },
    @{ Output = '03_Comparison_Report_Reading.html'; Sources = @('03_Comparison_Report.md'); Title = 'Comparison report' }
)
foreach ($PiItem in $PiItems) {
    $PiParts = [Collections.Generic.List[string]]::new()
    $PiPartIndex = 0
    foreach ($PiName in $PiItem.Sources) {
        $PiPath = Join-Path $PiLessonRoot $PiName
        if (-not (Test-Path -LiteralPath $PiPath -PathType Leaf)) {
            throw "Missing lesson: $PiName"
        }
        $PiBody = (ConvertFrom-Markdown -LiteralPath $PiPath).Html
        $PiBody = $PiBody.Replace('id="', ('id="doc' + $PiPartIndex + '-'))
        $PiParts.Add($PiBody)
        $PiPartIndex += 1
    }
    $PiBody = $PiParts -join '<hr>'
    $PiDiagram = Get-Content -LiteralPath (Join-Path $PiLessonRoot 'Control_Loop.svg') -Raw -Encoding utf8
    $PiBody = [regex]::Replace($PiBody, '(?s)<pre class="mermaid">.*?</pre>|<pre><code class="language-mermaid">.*?</code></pre>', { param($PiMatch) $PiDiagram })
    if ($PiBody.Contains('<pre class="mermaid">')) {
        throw 'Unrendered diagram remains in the lesson'
    }
    $PiShell = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + $PiItem.Title + '</title><style>' + $PiStyle + '</style><main><nav><a href="01_Control_Loop.html">控制流程</a><a href="01_Code_Explained.html">代码讲解</a><a href="02_Failure_Gallery.html">失败视频</a><a href="03_Comparison.html">实际对比</a></nav>' + $PiBody + '</main></html>'
    Set-Content -LiteralPath (Join-Path $PiLessonRoot $PiItem.Output) -Value $PiShell -Encoding utf8
    Write-Output $PiItem.Output
}
