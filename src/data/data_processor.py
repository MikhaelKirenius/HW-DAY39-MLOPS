import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
from typing import Tuple, Dict, Optional
from pathlib import Path
from src.utils.logger import default_logger as logger
from src.utils.config import config

class DataProcessor:
    """Data preprocessing pipeline"""
    
    def __init__(self, preprocessing_path: Optional[str] = None):
        """
        Initialize data processor
        
        Args:
            preprocessing_path: Path to save/load preprocessing objects
        """
        self.preprocessing_path = preprocessing_path or config.get('preprocessing_path', 'models/preprocessing')
        self.encoders: Dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()
        self.trained = False
        logger.info("Initialized DataProcessor")
    
    def _prepare_preprocessing_path(self) -> None:
        """Create preprocessing directory if it doesn't exist"""
        Path(self.preprocessing_path).mkdir(parents=True, exist_ok=True)
    
    def fit_transform(self, df: pd.DataFrame, target_col: str = 'SalePrice', test_df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Optional[pd.Series], Optional[pd.DataFrame]]:
        """
        Fit preprocessors and transform data
        
        Args:
            df: Input DataFrame
            target_col: Target column name
            test_df: Optional test DataFrame for aligning columns
            
        Returns:
            Tuple of transformed features, target, and (optionally) transformed test_df
        """
        try:
            logger.info("Starting fit_transform process")
            df = df.copy()

            if test_df is not None:
                test_df = test_df.copy()

            if "Id" in df.columns:
                df = df.drop(columns=["Id"])

            if test_df is not None and "Id" in test_df.columns:
                test_df = test_df.drop(columns=["Id"])

            col_none = [
                'PoolQC', 'MiscFeature', 'Alley', 'Fence','MasVnrType',
                'FireplaceQu','GarageQual','GarageFinish','GarageType',
                'GarageCond','BsmtFinType1','BsmtFinType2','BsmtExposure', 'BsmtQual'
            ]
            for col in col_none:
                if col in df.columns:
                    df[col] = df[col].fillna('None')
                if test_df is not None and col in test_df.columns:
                    test_df[col] = test_df[col].fillna('None')
            
            median_cols = ['LotFrontage', 'MasVnrArea']
            for col in median_cols:
                if col in df.columns:
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    if test_df is not None and col in test_df.columns:
                        test_df[col] = test_df[col].fillna(median_val)

            if 'GarageYrBlt' in df.columns:
                df['GarageYrBlt'] = df['GarageYrBlt'].fillna(0)
                if test_df is not None and 'GarageYrBlt' in test_df.columns:
                    test_df['GarageYrBlt'] = test_df['GarageYrBlt'].fillna(0)

            X = df.drop(columns=[target_col], errors='ignore')
            y = df[target_col] if target_col in df.columns else None
            if test_df is not None:
                test_X = test_df.copy()

            X = pd.get_dummies(X, drop_first=True)
            if test_df is not None:
                test_X = pd.get_dummies(test_X, drop_first=True)
                X, test_X = X.align(test_X, join='left', axis=1, fill_value=0)

            numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            logger.info("Fitting StandardScaler for numeric columns")

            X[numeric_cols] = self.scaler.fit_transform(X[numeric_cols])
            if test_df is not None:
                test_X[numeric_cols] = self.scaler.transform(test_X[numeric_cols])
            self.trained = True
            logger.info("Fit_transform completed successfully")
            if test_df is not None:
                return X, y, test_X
            return X, y
        except Exception as e:
            logger.error(f"Error in fit_transform: {str(e)}")
            raise
    
    def transform(self, df: pd.DataFrame, ref_columns: Optional[list] = None) -> pd.DataFrame:
        """
        Transform data using fitted preprocessors
        
        Args:
            df: Input DataFrame
            ref_columns: Optional list of columns to align to (from train)
        Returns:
            Transformed DataFrame
        """
        if not self.trained:
            raise ValueError("DataProcessor not fitted. Call fit_transform first.")
            
        try:
            logger.info("Starting transform process")
            X = df.copy()

            if "Id" in X.columns:
                X = X.drop(columns=["Id"])

            col_none = [
                'PoolQC', 'MiscFeature', 'Alley', 'Fence','MasVnrType',
                'FireplaceQu','GarageQual','GarageFinish','GarageType',
                'GarageCond','BsmtFinType1','BsmtFinType2','BsmtExposure', 'BsmtQual'
            ]
            for col in col_none:
                if col in X.columns:
                    X[col] = X[col].fillna('None')

            median_cols = ['LotFrontage', 'MasVnrArea']
            for col in median_cols:
                if col in X.columns:
                    median_val = X[col].median()
                    X[col] = X[col].fillna(median_val)
            if 'GarageYrBlt' in X.columns:
                X['GarageYrBlt'] = X['GarageYrBlt'].fillna(0)

            X = pd.get_dummies(X, drop_first=True)
            
            if ref_columns is not None:
                X = X.reindex(columns=ref_columns, fill_value=0)
            numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            X[numeric_cols] = self.scaler.transform(X[numeric_cols])
            logger.info("Transform completed successfully")
            return X
        except Exception as e:
            logger.error(f"Error in transform: {str(e)}")
            raise
    
    def save_preprocessors(self) -> None:
        """Save preprocessor objects"""
        try:
            logger.info(f"Saving preprocessors to {self.preprocessing_path}")
            self._prepare_preprocessing_path()
            
            joblib.dump(
                self.encoders,
                Path(self.preprocessing_path) / 'encoders.joblib'
            )
            
            joblib.dump(
                self.scaler,
                Path(self.preprocessing_path) / 'scaler.joblib'
            )
            
            logger.info("Preprocessors saved successfully")
            
        except Exception as e:
            logger.error(f"Error saving preprocessors: {str(e)}")
            raise
    
    def load_preprocessors(self) -> None:
        """Load preprocessor objects"""
        try:
            logger.info(f"Loading preprocessors from {self.preprocessing_path}")
            
            encoders_path = Path(self.preprocessing_path) / 'encoders.joblib'
            self.encoders = joblib.load(encoders_path)
            
            scaler_path = Path(self.preprocessing_path) / 'scaler.joblib'
            self.scaler = joblib.load(scaler_path)
            
            self.trained = True
            logger.info("Preprocessors loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading preprocessors: {str(e)}")
            raise