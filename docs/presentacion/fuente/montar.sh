# une las 3 partes con la mezcla -> out/final.mp4 y comprueba duración, fotogramas y sonido
set -e; cd "$(dirname "$0")"; printf "file 'p0.mp4'\nfile 'p1.mp4'\nfile 'p2.mp4'\n" > out/lista.txt
ffmpeg -v error -y -f concat -i out/lista.txt -i out/mix.wav -map 0:v -map 1:a -c:v libx264 -preset medium -crf 28 -profile:v high -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -c:a aac -b:a 192k -movflags +faststart -metadata title="Neuronal Studio" -shortest out/final.mp4
ffprobe -v error -count_packets -show_entries stream=codec_name,width,height,nb_read_packets,duration,pix_fmt,color_range -of compact out/final.mp4; ls -la out/final.mp4
