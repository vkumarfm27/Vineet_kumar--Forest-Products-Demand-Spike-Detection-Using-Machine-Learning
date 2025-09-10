import pandas as pd
import numpy as np

def load_data(filename='iit_dataset.xlsx'):
    df = pd.read_excel(filename)
    df['date'] = pd.to_datetime(df['date'])
    return df

def preprocess_and_engineer(df):
    df['gdp_urb_interaction'] = df['gdp_per_capita'] * df['urbanization_rate']
    df['forest_pop_interaction'] = df['forest_cover_percent'] * df['population_density']
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['week_sin'] = np.sin(2 * np.pi * df['week_of_year'] / 52)
    df['week_cos'] = np.cos(2 * np.pi * df['week_of_year'] / 52)
    df['region_mean_interest'] = df.groupby(['date', 'region'])['search_interest'].transform('mean')
    df['category_mean_interest'] = df.groupby(['date', 'product_category'])['search_interest'].transform('mean')
    return df.dropna(subset=['search_interest_lag_1w', 'search_interest_lag_2w', 'search_interest_lag_4w']).copy()

if __name__ == '__main__':
    df = load_data()
    df = preprocess_and_engineer(df)
    df.to_excel('iit_dataset_enhanced.xlsx', index=False)
    print("Enhanced dataset saved to iit_dataset_enhanced.xlsx")
