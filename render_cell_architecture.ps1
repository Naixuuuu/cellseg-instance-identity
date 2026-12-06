Add-Type -AssemblyName System.Drawing
$bmp = New-Object System.Drawing.Bitmap 3000,1900
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.SmoothingMode = 'AntiAlias'
$g.TextRenderingHint = 'AntiAliasGridFit'
$g.Clear([System.Drawing.Color]::White)
$ink = '#243342'; $gray = '#667582'; $orange = '#D87920'; $blue = '#357CAD'
function Brush($c) { New-Object System.Drawing.SolidBrush ([System.Drawing.ColorTranslator]::FromHtml($c)) }
function Text($s,$x,$y,$w,$h,$size=28,$color='#243342',$bold=$false,$align='Center') {
 $style = [System.Drawing.FontStyle]::Regular
 if($bold){$style=[System.Drawing.FontStyle]::Bold}
 $font=New-Object System.Drawing.Font('Segoe UI',$size,$style,[System.Drawing.GraphicsUnit]::Pixel)
 $sf=New-Object System.Drawing.StringFormat
 $sf.Alignment=[System.Drawing.StringAlignment]::$align
 $sf.LineAlignment=[System.Drawing.StringAlignment]::Center
 $g.DrawString($s,$font,(Brush $color),[System.Drawing.RectangleF]::new($x,$y,$w,$h),$sf)
 $font.Dispose();$sf.Dispose()
}
function Box($x,$y,$w,$h,$title,$sub,$kind='standard',$size=31){
 $stroke=$gray;$fill='#F3F5F7'
 if($kind -eq 'work'){$stroke=$orange;$fill='#FFF2E5'}
 if($kind -eq 'prior'){$stroke=$blue;$fill='#EDF5FB'}
 $g.FillRectangle((Brush $fill),$x,$y,$w,$h)
 $pen=New-Object System.Drawing.Pen ([System.Drawing.ColorTranslator]::FromHtml($stroke)),3
 $g.DrawRectangle($pen,$x,$y,$w,$h)
 if($sub){Text $title ($x+12) ($y+10) ($w-24) 46 $size $stroke $true; Text $sub ($x+12) ($y+58) ($w-24) ($h-65) 27 $ink}
 else {Text $title ($x+10) ($y+8) ($w-20) ($h-16) $size $stroke $true}
 $pen.Dispose()
}
function Arrow($pts,$color='#667582',$dash=$false,$width=4){
 $pen=New-Object System.Drawing.Pen ([System.Drawing.ColorTranslator]::FromHtml($color)),$width
 if($dash){$pen.DashStyle='Dash'}
 for($i=0;$i -lt ($pts.Count-1);$i++){$g.DrawLine($pen,[single]$pts[$i][0],[single]$pts[$i][1],[single]$pts[$i+1][0],[single]$pts[$i+1][1])}
 $a=$pts[$pts.Count-2];$b=$pts[$pts.Count-1]
 $angle=[Math]::Atan2(($b[1]-$a[1]),($b[0]-$a[0]));$len=17;$half=8
 $px=$b[0]-$len*[Math]::Cos($angle);$py=$b[1]-$len*[Math]::Sin($angle)
 $tri=[System.Drawing.PointF[]]@([System.Drawing.PointF]::new($b[0],$b[1]),[System.Drawing.PointF]::new($px+$half*[Math]::Sin($angle),$py-$half*[Math]::Cos($angle)),[System.Drawing.PointF]::new($px-$half*[Math]::Sin($angle),$py+$half*[Math]::Cos($angle)))
 $g.FillPolygon((Brush $color),$tri);$pen.Dispose()
}
# Highlighted statement of the architectural contribution.
$g.FillRectangle((Brush '#FFF2E5'),60,40,2880,255)
$g.FillRectangle((Brush $orange),60,40,12,255)
Text 'Architectural innovation: the grouping prediction is fed back into the features, and the prediction is repeated.' 95 60 2810 70 37 $orange $true
Text 'features → predict → re-average within groups → features → predict' 100 143 2800 65 40 $ink $true
Text 'A loop: the network reshapes its own input representation.' 100 216 2800 52 31 $ink
# Input path.
Arrow @(@(330,420),@(390,420))
Arrow @(@(790,420),@(870,420))
Arrow @(@(1310,420),@(1415,420),@(1415,505),@(710,505),@(710,620)) $blue
Box 80 365 250 110 'Input image' ''
Box 390 365 400 110 'Input adaptation' '[standard]'
Box 870 350 440 140 'AAM [prior]' "Image statistics → scale and shift`nNo stain labels" 'prior' 31
Text 'Encoder [prior]' 290 545 410 48 34 $blue $true
Text 'RFB skip pathways [prior]' 1110 545 540 48 34 $blue $true
Text 'Decoder [prior]' 1690 545 420 48 34 $blue $true
# Encoder links: stepped downsampling path.
Arrow @(@(710,730),@(710,775),@(800,775),@(800,840))
Arrow @(@(800,950),@(800,995),@(890,995),@(890,1060))
Arrow @(@(890,1170),@(890,1215),@(980,1215),@(980,1280))
# Skip pathways.
Arrow @(@(860,675),@(1250,675))
Arrow @(@(950,895),@(1250,895))
Arrow @(@(1040,1115),@(1250,1115))
Arrow @(@(1130,1335),@(1250,1335))
Arrow @(@(1510,675),@(1700,675))
Arrow @(@(1510,895),@(1780,895))
Arrow @(@(1510,1115),@(1860,1115))
Arrow @(@(1510,1335),@(1640,1335))
# Bottleneck and upward decoder path.
Arrow @(@(1990,1280),@(1990,1170)) $orange
Arrow @(@(1990,1060),@(1990,1010),@(1910,1010),@(1910,950))
Arrow @(@(1910,840),@(1910,790),@(1830,790),@(1830,730))
Text '↑ upsample' 2010 1190 145 50 24 $gray
Text '↑ upsample' 2010 975 145 50 24 $gray
Text '↑ upsample' 1930 755 175 50 24 $gray
Box 560 620 300 110 'Stage1' '144 @ 1/4' 'prior'
Box 650 840 300 110 'Stage2' '288 @ 1/8' 'prior'
Box 740 1060 300 110 'Stage3' '576 @ 1/16' 'prior'
Box 830 1280 300 110 'Stage4' '1152 @ 1/32' 'prior'
Box 1250 620 260 110 'RFB1' '64 @ 1/4' 'prior'
Box 1250 840 260 110 'RFB2' '64 @ 1/8' 'prior'
Box 1250 1060 260 110 'RFB3' '64 @ 1/16' 'prior'
Box 1250 1280 260 110 'RFB4' '64 @ 1/32' 'prior'
Box 1700 620 260 110 'up3' '64 @ 1/4' 'prior'
Box 1780 840 260 110 'up2' '64 @ 1/8' 'prior'
Box 1860 1060 260 110 'up1' '64 @ 1/16' 'prior'
Box 1640 1280 450 125 '★ GFB [this work]' 'Bottleneck: 1/32' 'work' 34
# Output branches originate from the last decoder stage.
Arrow @(@(1960,675),@(2160,675),@(2160,560),@(2240,560))
Arrow @(@(2160,675),@(2160,840),@(2240,840)) $orange
$g.FillEllipse((Brush $ink),2153,668,14,14)
Box 2240 475 650 180 'Semantic head [standard]' "1×1 conv → 1 channel`nBilinear ×4" 'standard' 33
Box 2240 755 650 170 'Boundary head [this work]' '1×1 conv → boundary probability' 'work' 32
# Both output probabilities feed standard instance separation.
Arrow @(@(2890,560),@(2930,560),@(2930,1055),@(2890,1055))
Arrow @(@(2565,925),@(2565,995)) $orange
Box 2240 995 650 120 'Watershed [standard]' '' 'standard' 34
# Prior decoder conditioning uses a dashed modulation edge.
Box 2240 1245 650 165 'FiLM [prior]' 'Stain classification head → embedding' 'prior' 34
Arrow @(@(2240,1325),@(2165,1325),@(2165,895),@(2040,895)) $blue $true
Text 'Decoder modulation' 2150 1150 730 55 27 $blue
# Training configuration, separate from the inference graph.
$pen=New-Object System.Drawing.Pen ([System.Drawing.ColorTranslator]::FromHtml('#DCE2E7')),2
$g.DrawLine($pen,80,1490,2920,1490)
Text 'TRAINING CONFIGURATION' 85 1510 900 50 26 $gray $true 'Near'
Box 85 1580 1380 135 'Hierarchical sampling [prior]' 'Training only; zero inference overhead' 'prior' 33
Box 1550 1580 1365 135 'Full fine-tuning [this work]' '' 'work' 34
# Legend.
Text 'Legend' 85 1780 180 50 29 $ink $true 'Near'
$g.FillRectangle((Brush '#FFF2E5'),300,1790,38,30)
$g.DrawRectangle((New-Object System.Drawing.Pen ([System.Drawing.ColorTranslator]::FromHtml($orange)),3),300,1790,38,30)
Text 'this work' 355 1775 300 60 28 $ink $false 'Near'
$g.FillRectangle((Brush '#EDF5FB'),850,1790,38,30)
$g.DrawRectangle((New-Object System.Drawing.Pen ([System.Drawing.ColorTranslator]::FromHtml($blue)),3),850,1790,38,30)
Text 'prior work, cited' 905 1775 490 60 28 $ink $false 'Near'
$g.FillRectangle((Brush '#F3F5F7'),1510,1790,38,30)
$g.DrawRectangle((New-Object System.Drawing.Pen ([System.Drawing.ColorTranslator]::FromHtml($gray)),3),1510,1790,38,30)
Text 'standard' 1565 1775 300 60 28 $ink $false 'Near'
Arrow @(@(2170,1805),@(2300,1805)) $blue $true
Text 'modulation' 2330 1775 400 60 28 $ink $false 'Near'
$path='cell_segmentation_architecture.png'
$bmp.Save($path,[System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose();$bmp.Dispose()
Get-Item $path | Select-Object FullName,Length
