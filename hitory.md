## current
* images_extraction_v1.py
extract images from papers automatically save them in folders for each paper

## experiments
* first run 100 papers - 58 images found - without vision, only using caption and semantic matching.
* script: batch_paper_processing.py
* paper_list_counts_63_v1.csv

i checked some results, its basically right, will get more captions right when theres actually many circuits in the paper, but also the false positive is quite high, without actually looking at the figure itself. 
cause some are actually describing the theory or formulas only.