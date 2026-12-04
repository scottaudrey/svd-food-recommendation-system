# Predicting Recipe Ratings with Low-Rank Matrices

![Test error of every model we built](figures/hero.png)

**The rank-1 SVD model had the lowest test RMSE at 0.6501 stars across 482 held-out ratings, about .23% lower than the recipe-average baseline (0.6516).**



## The question
Can you predict what someone will like from what everyone else
likes? If we use a list of recipes and their ratings, can we use that data to figure out what recipes are more likely to be preferred? 

## The idea
Put the ratings in a matrix: one row per user, one column per
recipe. About 98.8% of the ratings matrix is empty. If tastes depend on a few hidden
factors, the full matrix should be close to low rank. We predict the baseline (average + user effect + recipe effect), then let the
SVD fill in the personal part with its best rank-k approximation.
We held out 482 of 15,795 ratings (3.1%) for testing and used the remaining ratings for training and validation.

## Results
1. **Rank-1 SVD with recipe-average filling performed best on the validation set.** Its validation RMSE was 0.6628, compared with 0.8774 for the best baseline-plus-SVD model and 0.8738 for the best iterative SVD model.**
   
![Validation RMSE by SVD rank](figures/rmse_vs_k.png)
2. **Through analysis, it seems as if the SVD did not separate recipes based on taste or type of food, but rather looks for one item, such as Cheeseburger Soup for factor 1 (+0.941) , Creamy White Chili for factor 2 (-0.888), and Teriyaki Chicken Thighs for factor 3 (+0.851).** 

## Limitations
- There is a very noticeable skew towards 5 stars. The overall average for ratings is 4.725.
- The data set is very large, with over 15,000 ratings. The ratings matrix has 12,420 users and 100 ratings, which made it harder to separate recipes into different categories.

## How to run it
Open any notebook in `notebooks/`, click "Open in Colab", then
Runtime -> Run all. Each notebook downloads the data itself.
Our functions are in `src/evaluate.py` and `src/models.py`.

## Data and references
- Ali, A., Matuszewski, S., & Czupyt, J. (2023). [Recipe Reviews and User Feedback](https://doi.org/10.24432/C5FG95) [Dataset]. UCI Machine Learning Repository. Licensed under CC BY 4.0. The notebooks download a copy from our GitHub release.
- C. Eckart and G. Young (1936), The approximation of one matrix
by another of lower rank, Psychometrika 1, 211-218.

## Use of AI tools
We used ChatGPT to review the repository against Milestone requirements to verify completion.

## About
Audrey Scott, Ryan Newhouse, Joshua Gould, Ishaan Cheema, Rivers Amyette, MATH 344L, University of South Carolina, Fall 2026.
