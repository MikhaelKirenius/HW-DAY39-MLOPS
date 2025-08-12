from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from typing import Dict, Any, Type
from src.utils.logger import default_logger as logger
from src.utils.config import config

class ModelFactory:
    """Factory class for creating ML models"""
    
    @staticmethod
    def get_model_config() -> Dict[str, Dict[str, Any]]:
        """Get model configurations"""
        return {
            'random_forest': {
                'class': RandomForestRegressor,
                'params': {
                    'n_estimators': 300,
                    'max_depth': 20,
                    'min_samples_split': 2,
                    'random_state': 42
                }
            },
            'xgb': {
                'class': xgb.XGBRegressor,
                'params': {
                    'learning_rate': 0.1,
                    'max_depth': 3,
                    'n_estimators': 500,
                    'subsample': 0.8,
                    'random_state': 42
                }
            }
        }
    
    @classmethod
    def create_model(cls, model_type: str) -> Any:
        """
        Create model instance
        
        Args:
            model_type: Type of model to create
            
        Returns:
            Model instance
        """
        try:
            logger.info(f"Creating model of type: {model_type}")
            
            model_configs = cls.get_model_config()
            
            if model_type not in model_configs:
                raise ValueError(f"Unknown model type: {model_type}")
            
            model_info = model_configs[model_type]
            model_class = model_info['class']
            model_params = model_info['params']
            
            config_params = config.get(f'model_params.{model_type}', {})
            model_params.update(config_params)
            
            model = model_class(**model_params)
            
            logger.info(f"Successfully created {model_type} model")
            return model
            
        except Exception as e:
            logger.error(f"Error creating model: {str(e)}")
            raise

class SalePriceModel:
    """Base class for sale price prediction models"""

    def __init__(self, model_type: str):
        """
        Initialize sale price model
        
        Args:
            model_type: Type of model to use
        """
        self.model_type = model_type
        self.model = None
        logger.info(f"Initialized SalePriceModel with type: {model_type}")

    def build(self) -> None:
        """Build model instance"""
        try:
            logger.info(f"Building {self.model_type} model")
            self.model = ModelFactory.create_model(self.model_type)
            logger.info("Model built successfully")
        except Exception as e:
            logger.error(f"Error building model: {str(e)}")
            raise
    
    def get_params(self) -> Dict[str, Any]:
        """Get model parameters"""
        if self.model is None:
            raise ValueError("Model not built yet")
        return self.model.get_params()
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance if available"""
        if self.model is None:
            raise ValueError("Model not built yet")
            
        try:
            if hasattr(self.model, 'feature_importances_'):
                return self.model.feature_importances_
            else:
                logger.warning("Model doesn't support feature importance")
                return None
        except Exception as e:
            logger.error(f"Error getting feature importance: {str(e)}")
            raise