$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms.DataVisualization
$reports = Join-Path (Split-Path $PSScriptRoot) 'reports'
$rows = Import-Csv (Join-Path $reports 'realtalk-cumulative-usage.csv')
$chart = New-Object System.Windows.Forms.DataVisualization.Charting.Chart
try {
    $chart.Width = 1100
    $chart.Height = 650
    $area = $chart.ChartAreas.Add('Usage')
    $area.AxisX.Title = 'Questions asked of the same archived conversation'
    $area.AxisY.Title = 'Mean cumulative reader input (millions of tokens)'
    $area.AxisX.Minimum = 0
    $area.AxisX.Maximum = 70
    $area.AxisX.Interval = 10
    $area.AxisY.Minimum = 0
    $area.AxisY.LabelStyle.Format = '0.0'
    foreach ($axis in @($area.AxisX,$area.AxisY)) {
        $axis.MajorGrid.LineColor = [Drawing.Color]::Gainsboro
    }
    [void]$chart.Titles.Add('REALTALK | First 70 questions in each of 10 conversations')
    [void]$chart.Legends.Add('Systems')
    foreach ($system in @('full','rageq4k','v3-4k')) {
        $series = $chart.Series.Add($system)
        $series.ChartType = 'Line'
        $series.BorderWidth = 3
        $series.Color = [Drawing.ColorTranslator]::FromHtml(@{full='#565867';rageq4k='#cc662d';'v3-4k'='#008583'}[$system])
        [void]$series.Points.AddXY(0,0)
        $groups = $rows | Where-Object system -eq $system | Group-Object queries -AsHashTable -AsString
        foreach ($round in 1..70) {
            $points = $groups[[string]$round]
            if ($points.Count -ne 10) { throw "Missing conversation for $system round $round" }
            $mean = ($points | Measure-Object reader_in -Average).Average
            [void]$series.Points.AddXY($round, $mean / 1000000)
        }
    }
    $chart.SaveImage((Join-Path $reports 'realtalk-cumulative-usage.png'), 'Png')
} finally {
    $chart.Dispose()
}
