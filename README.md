# 🛍️ Customer Segmentation using Machine Learning

## 📌 Overview
This project performs **customer segmentation** using unsupervised machine learning.  
The goal is to group customers into clusters based on their **spending behavior** and **demographic attributes** such as income and age.  
Businesses can use these insights to improve **targeted marketing** and **personalized strategies**.

---

## 🗂️ Dataset
We used the **Mall Customers dataset**, which contains the following key features:
- `CustomerID`
- `Gender`
- `Age`
- `Annual Income (k$)`
- `Spending Score (1–100)`

---

## ⚙️ Tech Stack
- Python 🐍  
- Pandas & NumPy (data handling)  
- Matplotlib & Seaborn (data visualization)  
- Scikit-learn (K-Means clustering, preprocessing)  

---

## 🚀 Workflow
1. Data loading & preprocessing  
2. Exploratory Data Analysis (EDA)  
3. Feature selection (Age, Income, Spending Score)  
4. Apply **K-Means clustering**  
5. Visualize customer segments  

---

## 📊 Results
- Customers are divided into distinct clusters based on **Annual Income** and **Spending Score**.  
- Example groups:
  - High income, high spending  
  - Low income, high spending  
  - High income, low spending  
  - Low income, low spending  

---

## ▶️ How to Run
1. Clone the repo:
   ```bash
   git clone https://github.com/San99-dev/Customer-Segmentation.git
   cd customer-segmentation
Install dependencies:

pip install -r requirements.txt

Run the Jupyter Notebook:

jupyter notebook customer_segmentation.ipynb

📈 Example Visualization

The following is an example of customer clusters plotted using K-Means:
<img width="695" height="470" alt="output_5_0" src="https://github.com/user-attachments/assets/9ae04d9f-6de7-4925-9a70-b452a44fc8c6" />

<img width="562" height="455" alt="output_3_0" src="https://github.com/user-attachments/assets/f4be16b6-d5b2-4fa6-88e0-541ee614af70" />

📄 License

This project is licensed under the MIT License.

🙌 Acknowledgements

Kaggle Mall Customers dataset

Inspired by real-world customer behavior analysis

