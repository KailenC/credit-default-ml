# Credit Default ML Report

## Preprocessing - David

## Models - Kailen
- I chose 4 different models based on what we did in class: Logistic regression, Random Forest, Decision Tree, and Histogram Gradient Boosting
- Cross validated models with 5-fold stratified cross validation, to find the best model to proceed to final testing with, without using training data to update the final tests.
- Created a function to tune each of the 4 models with a space of input parameters and ran them through RandomizedSearchCV
- Based on cross validation, chose random forest as the final model to run the test set through

## Interpretability - Kailen
- There are a few interesting things that I noticed when looking at the dataset.
- [Image in Cell 2: Correlation](notebooks/data_insights.ipynb)
- [Image in Cell 3: Permutation importance](notebooks/data_insights.ipynb)
- Both of these images show how much the pay_* features of the data have a very high correlation to defaulting especially pay_september. The thing is, is that the pay_* feature is measuring how late the payment was for each month. Pay_* ends up being a very easy thing to learn, because if someone is making their payments late every month it is much more likely they will default next month. 
- We didn't have time to try training the model without this feature, but it might be interesting to see if the model gets the same conclusions without the pay_* feature.

## Fairness - David

## Conclusion + Evaluation

## Future Steps

## AI Disclosure