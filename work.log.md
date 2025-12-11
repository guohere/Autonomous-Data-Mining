## currently
play with 2 papers, one with many quantum circuits and one without,
do the text processing and figure classifier test.
then scale it up.


## ideas, to do
* data analysis
* extract figures and descritive context of each captions in each paper
analyse the similirity, semantic embedding map, visualization, topic category, distribution.
how much relevant to quantum circuits and gates, algorithms and problems.
these things will be helpful to decide the threshold for text classification for caption is relevant to circuit or not.
and how much do we actually need vision language model?


## next
1. based on the caption, semantic understanding 
is it relevant to quantum circuit or not.
if yes, keep it other wise skip it.

2. if its quantum circuit caption, also trying to filter out the not relevant descriptions. cause might sth descriptions repeating, cause of Fig 1 name repeating in the appendix or ending of the paper.

3. try to figure out with text in paper, what kind of problem it solve, what kind of quantum gates it involves

4. integrate with vision methods to recognize the quantum gates and methods in the figure.


## done
* extract the metadata from paper for each captions
