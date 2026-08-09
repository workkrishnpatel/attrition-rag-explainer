"""
generate_data.py
-----------------
Generates a realistic, reproducible HR Employee Attrition dataset.

Why synthetic instead of downloading Kaggle's IBM HR Attrition CSV?
- No Kaggle auth / API key needed anywhere in the pipeline (important for
  a clean one-click deploy).
- Fully reproducible with a fixed random seed -> everyone who clones this
  repo gets the exact same data, so the experiment reports in
  experiments/ always match the retrained models.
- Same spirit / schema as the classic IBM HR Attrition dataset, with
  realistic feature correlations baked in (overtime, low satisfaction,
  low income, high distance from home -> higher attrition probability),
  so the resulting ML experiments and RAG answers are meaningful.

Run:
    python data/generate_data.py
Produces:
    data/hr_attrition.csv
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_EMPLOYEES = 1500


def generate_hr_dataset(n=N_EMPLOYEES, seed=RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    departments = ["Sales", "Research & Development", "Human Resources"]
    dept_weights = [0.30, 0.60, 0.10]

    job_roles_by_dept = {
        "Sales": ["Sales Executive", "Sales Representative", "Manager"],
        "Research & Development": [
            "Research Scientist",
            "Laboratory Technician",
            "Manufacturing Director",
            "Research Director",
        ],
        "Human Resources": ["Human Resources", "HR Manager"],
    }

    education_fields = [
        "Life Sciences",
        "Medical",
        "Marketing",
        "Technical Degree",
        "Human Resources",
        "Other",
    ]

    rows = []
    for _ in range(n):
        age = int(np.clip(rng.normal(37, 9), 18, 60))
        department = rng.choice(departments, p=dept_weights)
        job_role = rng.choice(job_roles_by_dept[department])
        distance_from_home = int(np.clip(rng.exponential(8), 1, 29))
        education = int(rng.integers(1, 6))
        education_field = rng.choice(education_fields)
        years_at_company = int(np.clip(rng.exponential(5), 0, 37))
        years_in_current_role = int(min(years_at_company, np.clip(rng.exponential(3), 0, 18)))
        total_working_years = int(max(years_at_company, np.clip(age - 22 + rng.normal(0, 2), 0, 40)))
        num_companies_worked = int(np.clip(rng.poisson(2.5), 0, 9))
        monthly_income = int(np.clip(
            2000 + total_working_years * 250 + rng.normal(0, 1500)
            + (2000 if job_role in ("Manager", "Research Director", "Manufacturing Director", "HR Manager") else 0),
            1000, 20000,
        ))
        overtime = rng.choice(["Yes", "No"], p=[0.30, 0.70])
        job_satisfaction = int(rng.integers(1, 5))
        environment_satisfaction = int(rng.integers(1, 5))
        work_life_balance = int(rng.integers(1, 5))
        job_involvement = int(rng.integers(1, 5))
        relationship_satisfaction = int(rng.integers(1, 5))
        performance_rating = int(rng.choice([3, 4], p=[0.85, 0.15]))
        training_times_last_year = int(rng.integers(0, 7))
        marital_status = rng.choice(["Single", "Married", "Divorced"], p=[0.32, 0.46, 0.22])
        business_travel = rng.choice(
            ["Non-Travel", "Travel_Rarely", "Travel_Frequently"], p=[0.10, 0.71, 0.19]
        )
        gender = rng.choice(["Male", "Female"], p=[0.6, 0.4])
        stock_option_level = int(rng.integers(0, 4))
        percent_salary_hike = int(rng.integers(11, 26))

        # --- Attrition probability model (the "ground truth" signal) ---
        # Higher risk: overtime, low satisfaction/balance, low income,
        # far from home, few years at company, frequent travel.
        risk = -2.0
        risk += 1.15 if overtime == "Yes" else -0.2
        risk += (3 - job_satisfaction) * 0.35
        risk += (3 - work_life_balance) * 0.30
        risk += (3 - environment_satisfaction) * 0.20
        risk += (distance_from_home - 8) * 0.02
        risk += -0.00025 * (monthly_income - 6000)
        risk += -0.10 * min(years_at_company, 10)
        risk += 0.35 if business_travel == "Travel_Frequently" else 0.0
        risk += -0.15 if marital_status == "Married" else 0.05
        risk += 0.08 * num_companies_worked
        risk += rng.normal(0, 0.9)  # noise so the boundary isn't trivial

        prob_attrition = 1 / (1 + np.exp(-risk))
        attrition = "Yes" if rng.random() < prob_attrition else "No"

        rows.append(dict(
            Age=age,
            Department=department,
            JobRole=job_role,
            Education=education,
            EducationField=education_field,
            DistanceFromHome=distance_from_home,
            YearsAtCompany=years_at_company,
            YearsInCurrentRole=years_in_current_role,
            TotalWorkingYears=total_working_years,
            NumCompaniesWorked=num_companies_worked,
            MonthlyIncome=monthly_income,
            OverTime=overtime,
            JobSatisfaction=job_satisfaction,
            EnvironmentSatisfaction=environment_satisfaction,
            WorkLifeBalance=work_life_balance,
            JobInvolvement=job_involvement,
            RelationshipSatisfaction=relationship_satisfaction,
            PerformanceRating=performance_rating,
            TrainingTimesLastYear=training_times_last_year,
            MaritalStatus=marital_status,
            BusinessTravel=business_travel,
            Gender=gender,
            StockOptionLevel=stock_option_level,
            PercentSalaryHike=percent_salary_hike,
            Attrition=attrition,
        ))

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_hr_dataset()
    out_path = "data/hr_attrition.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows -> {out_path}")
    print(df["Attrition"].value_counts(normalize=True))
