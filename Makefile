lfm: lfm.mm
	clang++ -O2 -std=c++17 -fobjc-arc $< -framework Metal -framework Foundation -o $@

clean:
	rm -f lfm
