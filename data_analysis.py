# data_analysis_assignment.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_dataset():
    """
    Task 1: Load and Explore the Dataset
    """
    print("=" * 50)
    print("TASK 1: LOADING AND EXPLORING THE DATASET")
    print("=" * 50)
    
    try:
        # Load the Iris dataset
        iris = load_iris()
        
        # Create DataFrame
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df['species'] = iris.target
        df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
        
        print("✅ Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        
        # Display first few rows
        print("\nFirst 5 rows of the dataset:")
        print(df.head())
        
        # Explore data structure
        print("\nDataset information:")
        print(df.info())
        
        # Check for missing values
        print("\nMissing values in each column:")
        missing_values = df.isnull().sum()
        print(missing_values)
        
        # Clean dataset (though Iris dataset typically has no missing values)
        if missing_values.sum() > 0:
            print("\nCleaning dataset...")
            # Fill missing values with mean for numerical columns
            for col in df.select_dtypes(include=[np.number]).columns:
                if df[col].isnull().sum() > 0:
                    df[col].fillna(df[col].mean(), inplace=True)
            
            # For categorical columns, fill with mode
            for col in df.select_dtypes(include=['object']).columns:
                if df[col].isnull().sum() > 0:
                    df[col].fillna(df[col].mode()[0], inplace=True)
            
            print("✅ Dataset cleaned successfully!")
        else:
            print("✅ No missing values found. Dataset is clean!")
        
        return df
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return None

def basic_data_analysis(df):
    """
    Task 2: Basic Data Analysis
    """
    print("\n" + "=" * 50)
    print("TASK 2: BASIC DATA ANALYSIS")
    print("=" * 50)
    
    if df is None:
        print("❌ No data available for analysis")
        return
    
    try:
        # Basic statistics for numerical columns
        print("Basic statistics for numerical columns:")
        print(df.describe())
        
        # Group by species and compute mean for each numerical column
        print("\nMean values by species:")
        species_group = df.groupby('species').mean()
        print(species_group)
        
        # Additional insights
        print("\n" + "-" * 30)
        print("ADDITIONAL INSIGHTS")
        print("-" * 30)
        
        # Find which species has the largest sepal length
        max_sepal_length = species_group['sepal length (cm)'].idxmax()
        print(f"• Species with largest average sepal length: {max_sepal_length}")
        
        # Find which species has the smallest petal width
        min_petal_width = species_group['petal width (cm)'].idxmin()
        print(f"• Species with smallest average petal width: {min_petal_width}")
        
        # Check correlation between features
        correlation = df.select_dtypes(include=[np.number]).corr()
        print(f"\n• Correlation matrix:\n{correlation}")
        
        # Find strongest correlation (excluding self-correlation)
        max_corr = 0
        max_corr_features = ('', '')
        for i in range(len(correlation.columns)):
            for j in range(i+1, len(correlation.columns)):
                if abs(correlation.iloc[i, j]) > max_corr:
                    max_corr = abs(correlation.iloc[i, j])
                    max_corr_features = (correlation.columns[i], correlation.columns[j])
        
        print(f"• Strongest correlation: {max_corr_features[0]} vs {max_corr_features[1]} ({max_corr:.3f})")
        
    except Exception as e:
        print(f"❌ Error during analysis: {e}")

def create_visualizations(df):
    """
    Task 3: Data Visualization
    """
    print("\n" + "=" * 50)
    print("TASK 3: DATA VISUALIZATION")
    print("=" * 50)
    
    if df is None:
        print("❌ No data available for visualization")
        return
    
    try:
        # Create a figure with 2x2 subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Iris Dataset Analysis Visualizations', fontsize=16, fontweight='bold')
        
        # 1. Line chart - Trends of measurements by species (using index as pseudo-time)
        print("Creating line chart...")
        species_means = df.groupby('species').mean()
        axes[0, 0].plot(species_means.columns, species_means.loc['setosa'], 
                       marker='o', label='Setosa', linewidth=2)
        axes[0, 0].plot(species_means.columns, species_means.loc['versicolor'], 
                       marker='s', label='Versicolor', linewidth=2)
        axes[0, 0].plot(species_means.columns, species_means.loc['virginica'], 
                       marker='^', label='Virginica', linewidth=2)
        axes[0, 0].set_title('Average Measurements by Species')
        axes[0, 0].set_xlabel('Measurement Type')
        axes[0, 0].set_ylabel('Average Value (cm)')
        axes[0, 0].legend()
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Bar chart - Comparison of average petal length across species
        print("Creating bar chart...")
        avg_petal_length = df.groupby('species')['petal length (cm)'].mean()
        colors = ['lightcoral', 'lightblue', 'lightgreen']
        axes[0, 1].bar(avg_petal_length.index, avg_petal_length.values, color=colors)
        axes[0, 1].set_title('Average Petal Length by Species')
        axes[0, 1].set_xlabel('Species')
        axes[0, 1].set_ylabel('Average Petal Length (cm)')
        
        # Add value labels on bars
        for i, v in enumerate(avg_petal_length.values):
            axes[0, 1].text(i, v + 0.05, f'{v:.2f}', ha='center', va='bottom', fontweight='bold')
        
        # 3. Histogram - Distribution of sepal length
        print("Creating histogram...")
        axes[1, 0].hist(df['sepal length (cm)'], bins=15, color='skyblue', edgecolor='black', alpha=0.7)
        axes[1, 0].set_title('Distribution of Sepal Length')
        axes[1, 0].set_xlabel('Sepal Length (cm)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add mean line
        mean_sepal = df['sepal length (cm)'].mean()
        axes[1, 0].axvline(mean_sepal, color='red', linestyle='--', linewidth=2, 
                          label=f'Mean: {mean_sepal:.2f} cm')
        axes[1, 0].legend()
        
        # 4. Scatter plot - Relationship between sepal length and petal length
        print("Creating scatter plot...")
        colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
        for species in df['species'].unique():
            species_data = df[df['species'] == species]
            axes[1, 1].scatter(species_data['sepal length (cm)'], 
                              species_data['petal length (cm)'], 
                              label=species, alpha=0.7, s=50)
        
        axes[1, 1].set_title('Sepal Length vs Petal Length')
        axes[1, 1].set_xlabel('Sepal Length (cm)')
        axes[1, 1].set_ylabel('Petal Length (cm)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Adjust layout and save
        plt.tight_layout()
        plt.savefig('iris_analysis_visualizations.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Visualizations created and saved as 'iris_analysis_visualizations.png'")
        
        # Additional visualization: Correlation heatmap
        print("\nCreating additional visualization: Correlation heatmap...")
        plt.figure(figsize=(10, 8))
        numerical_df = df.select_dtypes(include=[np.number])
        correlation_matrix = numerical_df.corr()
        
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": .8})
        plt.title('Correlation Heatmap of Iris Dataset Features')
        plt.tight_layout()
        plt.savefig('iris_correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Correlation heatmap saved as 'iris_correlation_heatmap.png'")
        
    except Exception as e:
        print(f"❌ Error during visualization: {e}")

def main():
    """
    Main function to run all tasks
    """
    print("IRIS DATASET ANALYSIS ASSIGNMENT")
    print("=" * 40)
    
    # Task 1: Load and explore dataset
    df = load_and_explore_dataset()
    
    # Task 2: Basic data analysis
    basic_data_analysis(df)
    
    # Task 3: Data visualization
    create_visualizations(df)
    
    print("\n" + "=" * 50)
    print("ANALYSIS COMPLETE!")
    print("=" * 50)
    print("Files generated:")
    print("1. iris_analysis_visualizations.png - Main visualizations")
    print("2. iris_correlation_heatmap.png - Correlation heatmap")
    print("\nKey findings are displayed in the output above.")

if __name__ == "__main__":
    main()