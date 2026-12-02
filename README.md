# Customer Behavior Analysis using Machine Learning

## 📊 Project Overview
This project applies supervised and unsupervised machine learning techniques to the UCI Online Retail dataset (500k+ transactions) to predict customer purchasing frequency and segment customers into actionable behavioral groups. The analysis focuses on preventing data leakage, optimizing algorithms for specific business costs (false positives vs. false negatives), and translating model outputs into targeted marketing strategies.

## 🛠️ Tools & Techniques
*   **Python (scikit-learn, pandas):** Data preprocessing, feature engineering, and model evaluation.
*   **Supervised Learning:** Decision Tree, Random Forest, Support Vector Machine (SVM) for binary classification.
*   **Unsupervised Learning:** K-Means clustering for RFM (Recency, Frequency, Monetary) style segmentation.

## 💡 Key Insights
*   **Model Performance:** All classification models achieved 87–88% accuracy. SVM achieved the highest raw accuracy (88.02%), but Random Forest proved superior for retention because it minimized false negatives (identifying frequent buyers).
*   **Data Leakage Prevention:** Removed the 'Frequency' feature from the training set to prevent the model from achieving artificial 100% accuracy through memorization, ensuring legitimate behavioral patterns were learned.
*   **Algorithm-Specific Scaling:** Applied feature normalization only for SVM (since its RBF kernel uses Euclidean distance) and skipped it for tree-based models (which are invariant to scale), optimizing computational overhead.
*   **Customer Archetypes:** K-Means (K=3) revealed three distinct segments: Low-Value, Moderate-Value, and High-Value customers. Extreme "whale" outliers (avg £109k spend) were identified as distorting the clusters, requiring specialized VIP treatment.

## 🎯 Business Recommendations
*   **Retention:** Deploy the Random Forest model monthly to score and target at-risk, high-value customers with win-back campaigns.
*   **Cost-Efficiency:** Use the SVM model for acquisition campaigns when budget is tight, as it produced the fewest false positives (wasted marketing spend).
*   **Personalized Marketing:** Tailor campaigns by K-Means segment (e.g., discount-driven reactivation for Low-Value; white-glove service for High-Value).
*   **Production Readiness:** Cap extreme outliers at the 99th percentile before running K-Means in a live environment to ensure segmentation reflects the broader customer base.

## 📁 Project Reports
*   📄 **[Classification Report](classification_report.pdf)** (Supervised Learning)
*   📄 **[Clustering Report](clustering_report.pdf)** (Unsupervised Learning)
