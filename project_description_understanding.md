## Image to text dataset for Quantum Computing

Image to text models describe images and produce a short description of what can be seen in that image.


## challenges
* On schematic images, they do not work accurately, since these schematics are usually not part of their
training data


## Task
### Task 1 image extraction from papers
*  compile a dataset consisting of images, descriptive text and some additional data as outlined below

*  dataset shall only consist of schematic images showing quantum circuits as they are used in quantum computing.

* Go through your list of papers in the given order starting from the first one and extract all relevant images
from each paper.  As soon as you have found 250 images with quantum circuits, you can neglect all further
papers in the list. 

*  To verify and demonstrate the successful identifcation of relevant images, add a second column to your paper list, stating how many images you extracted from each paper

*  For the papers in your list you did not look into, leave the value blank. If you did not find an image in a paper you analyzed, set the value to zero. 

### Task 2 
* Save every valid image you find in PNG format exclusively in a folder ”images_<exam ID>”. Extract the
following information per image in your collection as json dictionary. 
Main key is your filename for the
image. The corresponding item is a dictionary containing the following data:
• arxiv number of the paper the image was found in (type: string)
• page number where the image is found (type: integer)
• figure number of the image in that paper (type: integer)
 quantum gates: A list of all quantum gates appearing in the image (type: list of strings)
• quantum problem: Which quantum problem, algorithm, ... is solved or realized with that quantum
gate, e.g. Shor’s algorithm (type: string)
• descriptions: A list of descriptive text parts from the paper (type: list of strings)
• text positions: Indicate a beginning and an end position of the texts found in ”descriptions”. Store
them as a tuple (beginning, end) in a list. (type: list of tuples) Describe the meaning of these positions
in the documentation

## requirements
* Use as few papers as possible, i.e. find all relevant images.

* Ensure that your dataset is correct, consistent and well formatted. Improve your dataset quality as far as
possible.

* Assess errors and quality issues that occur in your dataset, find solutions and describe them in the documentation.

* Your method must be generalizable to collect a considerably bigger dataset from all available and new papers.

* Therefore, your dataset must not be hand-crafted. Your methods must apply generally.

* All your methods must be reproducible, i.e. when they are re-run, they must yield the same results.


## Main focus
* development of a method for compiling such a dataset, evaluating and improving its quality as far as possible

* To this end, you compile a prototypical dataset with your method.

* this one seems like a hint, text positions
 text positions: Indicate a beginning and an end position of the texts found in ”descriptions”. Store
them as a tuple (beginning, end) in a list. (type: list of tuples) Describe the meaning of these positions
in the documentation



## Documentation
 Describe your information retrieval and selecton process for the images briefly in the documentation.



## Ideas
### Init ideas & methods
1. extract all information from a paper
(collect the meta infomation including figures and its description, page number, figure number)

2. to select the image 
a. use the hybrid search to find the quantum circuits or computing related text description in the scope of image caption or figure section. or Name Entiry Recognition

3. further process the images that collected by description only, by using the OCR, object detection to recognize the quantum gates. combine the description of the figure. 

4. hybrid search through the paper for a description of the problem or algorithm that the quantum gate in the image is solving. 

### keywords 
* quantum gates image recognition
* image extraction from PDF
* ArXiv.org download papers
* Name Entity Recognition
* Hybrid retrieving
* Vision Language model?

### questions and seaching
* quantum circuits
* quantum algorithms
* quantum gates

## asking
1. the paper have some extra pages, or appendix, their page index is starting from 1 again, should i track it ask it is shown in the paper or, as the real index, like the real number of pages.

2. quantum problem: Which quantum problem, algorithm, ... is solved or realized with that quantum
gate, e.g. Shor’s algorithm (type: string)

should we state both problem and algorithm or only pick one.