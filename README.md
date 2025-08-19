# 🚴 Cycle Hire ML Pipeline with Google Cloud Composer  

This project demonstrates how to build an **end-to-end ML data pipeline** using **Apache Airflow on Google Cloud Composer**.  
The pipeline extracts public cycle hire data from **BigQuery**, processes it into a training table, and prepares it for further ML tasks.  

---

## 📌 Features  
- **Apache Airflow DAG** orchestrating the workflow  
- **BigQuery Extract & Transform**: Creates a training dataset from London cycle hire data  
- **Weekly Scheduling**: Automatically refreshes the dataset every Sunday  
- **Reproducible Pipeline**: Ensures results can be tracked and debugged with persistent tables
