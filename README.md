# Customer Segmentation using K-Means Clustering

## Project Overview

This project uses Machine Learning to segment mall customers into different groups based on their Annual Income and Spending Score using the K-Means Clustering algorithm.

The main objective is to identify customer purchasing patterns and help businesses develop targeted marketing strategies.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Dataset Information

Dataset: Mall Customers Dataset

Total Records: 200

Features:
- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

## Project Workflow

1. Data Loading
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Data Visualization
5. Feature Scaling using StandardScaler
6. Optimal Cluster Selection using Elbow Method
7. K-Means Clustering
8. Customer Segmentation
9. Cluster Analysis
10. Business Insights

## Machine Learning Algorithm

K-Means Clustering

Number of Clusters: 5

The Elbow Method was used to determine the optimal number of clusters.

## Customer Segmentation Results

| Cluster | Customers | Customer Category |
|---|---:|---|
| 0 | 81 | Average Customers |
| 1 | 39 | Premium Customers |
| 2 | 22 | Young High-Spending Customers |
| 3 | 35 | High-Income Low-Spending Customers |
| 4 | 23 | Low-Income Low-Spending Customers |

## Business Insights

- Premium Customers: Target them with exclusive offers and loyalty rewards.
- Young High-Spending Customers: Promote affordable premium products.
- High-Income Low-Spending Customers: Use personalized marketing campaigns.
- Average Customers: Encourage repeat purchases through loyalty programs.
- Low-Income Low-Spending Customers: Offer budget-friendly products.

## Project Structure

```text
Customer-Segmentation-KMeans/
│
├── dataset/
│   └── Mall_Customers.csv
│
├── notebooks/
│   └── customer_segmentation.ipynb
│
├── outputs/
│   ├── customer_segments.csv
│   └── cluster_analysis.csv
│
├── README.md
└── requirements.txt
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd Customer-Segmentation-KMeans
```

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

`notebooks/customer_segmentation.ipynb`

## Results

The K-Means algorithm successfully divided 200 mall customers into five distinct segments.

These segments provide useful insights into customer behaviour and help businesses make data-driven marketing decisions.

## Author

Machine Learning & Data Science Project

**Project:** Customer Segmentation using K-Means Clustering

🌐 Live Demo:
https://lnkd.in/dxW9tRvp
