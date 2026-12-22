# Movie Recommendation System
![Python](https://img.shields.io/badge/Python-3-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-app-red)

## Problem and objective
Help users find movies they may enjoy among thousands of titles.

## Dataset
[MovieLens Latest Small](https://grouplens.org/datasets/movielens/) by GroupLens. See its README for usage terms.

## Workflow
Cleaning -> EDA -> Popularity, TF-IDF content, item-based collaborative, hybrid -> evaluation -> Streamlit.

## Evaluation (time-based split, K=10)
```
               Precision@10  Recall@10  MAP@10  NDCG@10
Method                                                 
Collaborative        0.0759     0.0663  0.0470   0.0959
Content              0.0085     0.0105  0.0043   0.0109
Hybrid               0.0473     0.0534  0.0292   0.0648
Popularity           0.0507     0.0417  0.0298   0.0645
```

## Features
Dashboard, analysis charts, movie search, four recommendation types, model comparison.

## Structure
app.py, recommender.py, requirements.txt, models/, notebooks/

## Run
pip install -r requirements.txt
streamlit run app.py

## Live demo
ADD-YOUR-LINK

## Screenshots
Add here.

## Learning outcomes
Recommender algorithms, ranking metrics, deployment.

## Future improvements
Tune hybrid weight on a validation set, add matrix factorization.

## Author
YOUR NAME  [SHAVEJ]
