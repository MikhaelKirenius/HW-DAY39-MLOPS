import pandas as pd
from pathlib import Path
from typing import Optional, Tuple
from src.utils.config import config
from src.utils.logger import default_logger as logger

ROOT_DIR = Path(__file__).resolve().parents[2]  

class DataLoader:
    """Data loading utilities"""
    
    def __init__(self, train_data_path: Optional[str] = None, test_data_path: Optional[str] = None):
        """
        Initialize data loader
        
        Args:
            data_path: Optional path to data file
        """
        self.train_data_path = ROOT_DIR / (train_data_path or config.get('train_data_path'))
        self.test_data_path = ROOT_DIR / (test_data_path or config.get('test_data_path'))
        logger.info(f"Train path: {self.train_data_path}, Test path: {self.test_data_path}")
    

    def load_train(self) -> pd.DataFrame:
        """
        Load training data from file

        Returns:
            pd.DataFrame: Loaded data
        """
        try:
            logger.info(f"Loading data from {self.train_data_path}")
            df = pd.read_csv(self.train_data_path)
            logger.info(f"Data Train loaded successfully with shape {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

    def load_test(self) -> pd.DataFrame:
        """
        Load test data from file

        Returns:
            pd.DataFrame: Loaded data
        """
        try:
            logger.info(f"Loading data from {self.test_data_path}")
            df = pd.read_csv(self.test_data_path)
            logger.info(f"Data Test loaded successfully with shape {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
       

    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validate loaded data
        
        Args:
            df: DataFrame to validate
            
        Returns:
            bool: True if validation passes
        """
        try:
            logger.info("Validating data")
            
            required_columns = config.get('required_columns', [])
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                logger.error(f"Missing required columns: {missing_columns}")
                return False
            
            null_counts = df.isnull().sum()
            if null_counts.any():
                logger.warning(f"Found null values:\n{null_counts[null_counts > 0]}")
            
            logger.info("Data validation completed")
            return True
        except Exception as e:
            logger.error(f"Error validating data: {e}")
            return False
    
    def split_features_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Split data into features and target
        
        Args:
            df: Input DataFrame
            
        Returns:
            Tuple containing features DataFrame and target Series
        """
        try:
            logger.info("Splitting features and target")
            target_column = config.get('target_column', 'SalePrice')

            X = df.drop(columns=[target_column])
            y = df[target_column]
            
            logger.info(f"Split completed. Features shape: {X.shape}, Target shape: {y.shape}")
            return X, y
        except Exception as e:
            logger.error(f"Error splitting features and target: {e}")
            raise
        

# cara testing data_loader.py
# if __name__ == "__main__":
#     try:
#         logger.info("inisialisasi class")
#         data_loader = DataLoader()
        
#         logger.info('Start Download dataset')
#         data_loader.load_train()
#         logger.info("Train Data loaded")
#         data_loader.load_test()
#         logger.info("Test Data loaded")
#     except:
#         logger.info("gagal load data")