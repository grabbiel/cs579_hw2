set title "Uint8 Value Histogram"
set xlabel "Pixel/Byte Value (0-255)"
set ylabel "Frequency"
set grid
set style fill solid 0.5
set boxwidth 1.0
plot "data.txt" with boxes title "Counts"
