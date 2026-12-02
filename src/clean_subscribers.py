import pandas as pd
from pathlib import Path

df=pd.read_csv('C:\\Users\\vemir\\OneDrive\\Desktop\\tataplay\\data\\raw\\subscribers.csv')
df.drop_duplicates(inplace=True)
city_mapping = {
    'Bangalore': 'Bengaluru',
    'Bengaluru': 'Bengaluru',
    'Bengaluru Urban': 'Bengaluru',
    'Bengaluru Rural': 'Bengaluru',
    'Bangalore Urban': 'Bengaluru',
    'Bangalore Rural': 'Bengaluru',
    'Mumbai': 'Mumbai',
    'Mumbai Suburban': 'Mumbai',
    'Thane': 'Mumbai',
    'Pune': 'Pune',
    'Pune Suburban': 'Pune',
    'Chennai': 'Chennai',
    'Chennai Suburban': 'Chennai',
    'Hyderabad': 'Hyderabad',
    'Hyderabad Suburban': 'Hyderabad',
    'Kolkata': 'Kolkata',
    'Kolkata Suburban': 'Kolkata',
    'Delhi': 'Delhi',
    'New Delhi': 'Delhi',
    'Gurgaon': 'Delhi',
    'Noida': 'Delhi',
    'Faridabad': 'Delhi',
    'Ghaziabad': 'Delhi',
    'Jaipur': 'Jaipur',
    'Jaipur Suburban': 'Jaipur',   
}
df['city'] = (df['city'].astype(str).str.strip().replace(city_mapping))    
df['auto_renew'] = (df['auto_renew'].astype('string').str.strip().str.lower() .replace({'yes': 'Yes','y': 'Yes', 'no': 'No','n': 'No'}))    
df['age'] = pd.to_numeric(df['age'], errors='coerce')
df.loc[
    (df['age'] < 10) | (df['age'] > 100),
      'age'
    ] = pd.NA
output_path = Path('C:\\Users\\vemir\\OneDrive\\Desktop\\tataplay\\data\\cleaned\\subscribers_cleaned.csv')
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)
print("Data cleaning completed. Cleaned data saved to 'subscribers_cleaned.csv'.")
print("Rows:", len(df))
print(df['city'].value_counts())
print(df['auto_renew'].value_counts())

