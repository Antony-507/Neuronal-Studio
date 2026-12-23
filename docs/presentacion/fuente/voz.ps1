Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$as=([System.WindowsRuntimeSystemExtensions].GetMethods()|?{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'})[0]
$s=New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$s.Voice=[Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices|?{$_.DisplayName -match 'Raul'}|select -First 1
$s.Options.SpeakingRate=1.05
foreach($c in (Get-Content "$PSScriptRoot\clips.json" -Raw -Encoding UTF8|ConvertFrom-Json)){
 $t=$as.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]).Invoke($null,@($s.SynthesizeTextToStreamAsync($c[1]))); $t.Wait()
 $st=[System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($t.Result); $f=[IO.File]::Create("$PSScriptRoot\voz-ref\$($c[0]).wav"); $st.CopyTo($f); $f.Close() }
