"""
Main script for running DodgePersonationAttack using configuration from YAML file.
This script handles model loading, attack initialization, and execution.
"""

# Standard library imports
import os
import sys
import logging
import yaml
import warnings

from masterface.utils.configs import find_config, build_result_dir

# Check for run_phase2=false EARLY, before any CUDA initialization
# This must happen before importing torch or any library that uses CUDA
def _check_phase2_early():
    """Check config for run_phase2 flag before CUDA initialization."""
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config_name', '--config', type=str)
    args, _ = parser.parse_known_args()
    
    if args.config_name:
        config_path = find_config(args.config_name)
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                if not config.get('run_phase2', True):
                    # Force CPU mode by hiding all GPUs
                    os.environ['CUDA_VISIBLE_DEVICES'] = ''
                    print("run_phase2=false detected: Disabling GPU (CUDA_VISIBLE_DEVICES='')")
                    return True
    return False

_phase2_disabled = _check_phase2_early()

# Configure TensorFlow environment BEFORE any other imports.
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress all but errors
os.environ['TF_CPP_MIN_VLOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
# retina-face (0.0.17) was written for Keras 2; under TF 2.16+/Keras 3 it
# applies raw TF ops to KerasTensors during model build, which Keras 3
# rejects. Route TF to the tf_keras compatibility package instead.
os.environ['TF_USE_LEGACY_KERAS'] = '1'
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)

# Suppress Python-level warnings
warnings.filterwarnings('ignore')

# Context manager to suppress stderr (including C++ warnings from TensorFlow)
class SuppressStderr:
    def __enter__(self):
        self.old_stderr_fd = os.dup(2)  # Duplicate stderr file descriptor
        self.devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.devnull, 2)  # Redirect stderr to /dev/null
        return self
    
    def __exit__(self, *args):
        os.dup2(self.old_stderr_fd, 2)  # Restore stderr
        os.close(self.old_stderr_fd)
        os.close(self.devnull)

import argparse
import time
import importlib.util
from PIL import Image
import numpy as np

def setup_device(config=None):
    """
    Setup PyTorch device based on configuration.
    If run_phase2=false, forces CPU mode to avoid GPU memory usage.
    """
    import torch
    
    # Check if GPU was already disabled at startup
    if _phase2_disabled or (config is not None and not config.get('run_phase2', True)):
        print("Using CPU mode (run_phase2=false)")
        return torch.device("cpu")
    
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"Number of CUDA devices: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"Device {i}: {torch.cuda.get_device_name(i)}")
    else:
        device = torch.device("cpu")
        print(f"Using device: {device}")
    
    return device

# Initial device setup (will be re-evaluated after config is loaded)
import torch

# Local imports - DPAttack will be imported later to avoid Keras conflicts

def save_model_size(model, model_name):
    """Save model size to a txt file."""
    try:
        is_pytorch = isinstance(model, torch.nn.Module)
        if is_pytorch:
            param_count = sum(p.numel() for p in model.parameters())
            param_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
        else:
            param_count = model.count_params() if hasattr(model, 'count_params') else 0
            param_size_mb = param_count * 4 / (1024 ** 2)  # Assuming float32
        
        with open(f'model_size_{model_name}.txt', 'w') as f:
            f.write(f"Model: {model_name}\n")
            f.write(f"Parameters: {param_count:,}\n")
            f.write(f"Size: {param_size_mb:.2f} MB\n")
        print(f"Model size: {param_count:,} parameters ({param_size_mb:.2f} MB)")
    except Exception as e:
        print(f"Could not calculate model size: {e}")

def load_face_mapper_model(model_name):
    """
    Dynamically load the face descriptor model based on the model name.
    
    Args:
        model_name (str): Name of the model to load
                         For custom models: "custom:<session_name>"
                         e.g., "custom:default_arcface_11-23-12-33-30"
        
    Returns:
        tuple: (face_mapper, face_mapper_unnormalizer, face_mapper_normalizer, model_input_size)
    """
    # Check if this is a custom model
    if model_name.startswith('custom:'):
        session_name = model_name.split(':', 1)[1]
        print(f"Loading custom model from session: {session_name}")
        
        # Import custom model mapper
        raise NotImplementedError("custom models not supported"); from src.face_mappers.custom_model_mapper import CustomModelMapper
        
        # Set session name
        CustomModelMapper.set_session_name(session_name)
        descriptor_class = CustomModelMapper
        
        # Get model and preprocessing functions
        print("Loading custom model...")
        face_mapper = descriptor_class.get_model(device='cpu')  # Initially load to CPU
        face_mapper.descriptor_class = descriptor_class
        face_mapper_unnormalizer = descriptor_class.undo_preprocessing
        face_mapper_normalizer = descriptor_class.perform_preprocessing
        model_input_size = descriptor_class.get_input_size()
        model_output_range = descriptor_class.get_model_output_range()
        
        print("Custom model loaded successfully")
        return face_mapper, face_mapper_unnormalizer, face_mapper_normalizer, model_input_size, model_output_range

    # Check if this is a face-verification model
    if model_name.startswith('fv:'):
        session_name = model_name.split(':', 1)[1]
        print(f"Loading face-verification model from session: {session_name}")

        raise NotImplementedError("fv: prefix models not supported"); from src.face_mappers.face_verification_mapper import FaceVerificationMapper
        FaceVerificationMapper.set_session_name(session_name)
        descriptor_class = FaceVerificationMapper

        face_mapper = descriptor_class.get_model(device='cpu')
        face_mapper.descriptor_class = descriptor_class
        face_mapper_unnormalizer = descriptor_class.undo_preprocessing
        face_mapper_normalizer = descriptor_class.perform_preprocessing
        model_input_size = descriptor_class.get_input_size()
        model_output_range = descriptor_class.get_model_output_range()

        return face_mapper, face_mapper_unnormalizer, face_mapper_normalizer, model_input_size, model_output_range

    # Standard model loading via the registry (configs use short names: arcface, cosface, ...)
    from masterface.models import get_model_class
    try:
        print(f"Loading model '{model_name}' from registry ...")
        descriptor_class = get_model_class(model_name)
        face_mapper = descriptor_class.get_model(device='cpu')
        face_mapper.descriptor_class = descriptor_class
        face_mapper_unnormalizer = descriptor_class.undo_preprocessing
        face_mapper_normalizer = descriptor_class.perform_preprocessing
        model_input_size = descriptor_class.get_input_size()
        model_output_range = descriptor_class.get_model_output_range()
        print("Model loaded successfully")
        return face_mapper, face_mapper_unnormalizer, face_mapper_normalizer, model_input_size, model_output_range
    
    except Exception as e:
        print(f"Detailed error during model loading: {str(e)}")
        raise

def load_configuration(config_name):
    """
    Load configuration from YAML file.
    
    Args:
        config_name (str): Name of the configuration file (without .yaml extension)
        
    Returns:
        dict: Configuration parameters
    """
    config_path = find_config(config_name)
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file {config_path} not found.")
    except yaml.YAMLError as e:
        raise ValueError(f"Configuration file {config_path} is not valid YAML: {e}")

def load_source_face(image_path):
    """
    Load source face image from file.
    
    Args:
        image_path (str): Path to the source face image
        
    Returns:
        numpy.ndarray: Loaded image as numpy array
    """
    try:
        source_face = np.array(Image.open(image_path))
        print(f'Source Face image name: {image_path.split("/")[-1]} shape: {source_face.shape}')
        return source_face
    except FileNotFoundError:
        raise FileNotFoundError(f"Source face image {image_path} not found.")

def parse_multi_dataset_config(config):
    """
    Parse multi-dataset configuration from new or old format.
    
    Args:
        config (dict): Configuration dictionary
        
    Returns:
        tuple: (matchset_datasets, unseen_matchset_datasets,
                lfw_matchset_ids, lfw_matchset_inst)
    """
    # Check if using new format (matchset/unseen_matchset dicts)
    if 'matchset' in config:
        # New format
        matchset_datasets = config.get('matchset', {})
        unseen_matchset_datasets = config.get('unseen_matchset', {})
        
        # Extract LFW-specific values for backward compatibility
        lfw_matchset = matchset_datasets.get('lfw', {})
        
        lfw_matchset_ids = [lfw_matchset.get('number_of_identities', 0)]
        lfw_matchset_inst = lfw_matchset.get('instances_per_identity', -1)
        
    else:
        # Old format - convert to new format
        matchset_datasets = {}
        unseen_matchset_datasets = {}
        
        # LFW configuration
        lfw_matchset_ids = config.get('match_set_number_of_identities_from_lfw_dataset_list', [0])
        lfw_matchset_inst = config.get('match_set_instances_per_identity', -1)
        
        # Create LFW entries
        if lfw_matchset_ids[0] > 0:
            matchset_datasets['lfw'] = {
                'number_of_identities': lfw_matchset_ids[0],
                'detector': config.get('detector', 'mtcnn'),
                'seed': config.get('seed_list', [1])[0],
                'instances_per_identity': lfw_matchset_inst
            }
        
        # CFP configuration (old format)
        cfp_dir = config.get('cfp_directory')
        if cfp_dir:
            cfp_config = {
                'number_of_identities': 500,  # Default
                'detector': config.get('detector', 'mtcnn'),
                'seed': config.get('seed_list', [1])[0],
                'instances_per_identity': config.get('cfp_instances_per_identity', -1),
                'directory': cfp_dir
            }
            
            if config.get('cfp_as_unseen_matchset', False):
                unseen_matchset_datasets['cfp'] = cfp_config
            else:
                matchset_datasets['cfp'] = cfp_config
    
    return (matchset_datasets, unseen_matchset_datasets,
            lfw_matchset_ids, lfw_matchset_inst)

def initialize_dp_attack(config, model_name, face_mapper, model_input_size,
                        face_mapper_unnormalizer, face_mapper_normalizer, source_face,
                        model_output_range, device, resolved_deriveImg_loss_function,
                        result_dir):
    """
    Initialize the DPAttack model with configuration parameters.
    
    Args:
        config (dict): Configuration parameters
        model_name (str): Name of the model
        face_mapper: Face descriptor model
        model_input_size: Input size required by the model
        face_mapper_unnormalizer: Unnormalizer function
        face_mapper_normalizer: Normalizer function
        source_face: Source face image array
        device: Device to use for the model
        resolved_deriveImg_loss_function: The actual loss function object to use.
        
    Returns:
        DPAttack: Initialized DPAttack instance
    """
    # Import DPAttack here to avoid Keras version conflicts during model loading
    # Suppress TensorFlow initialization warnings
    with SuppressStderr():
        from masterface.attack.orchestrator import DPAttack
    
    # Parse multi-dataset configuration
    (matchset_datasets, unseen_matchset_datasets,
     lfw_matchset_ids, lfw_matchset_inst) = parse_multi_dataset_config(config)
    
    # Create GA params dictionary
    ga_params = {
        'number_of_generations': config['GA_number_of_generations'],
        'sigma': 0.3,
        'population_size': config['GA_population_size'],
        'max_parallel_clusters': config.get('GA_max_parallel_clusters', None)
    }
    print(f"GA_max_parallel_clusters: {config.get('GA_max_parallel_clusters', None)}")
    print(f"final_k (J-Attack sub-clustering): {config.get('final_k', 1)}")

    return DPAttack(
        model_name=model_name,
        actual_model_name=config['model_name'],
        face_mapper=face_mapper,
        img_size=model_input_size,
        img_unnormalizer_function=face_mapper_unnormalizer,
        img_normalizer_function=face_mapper_normalizer,
        distance_func=config['distance_func'],
        use_threshold_type=config.get('use_threshold_type', 'far001_from_below'),
        matchset_threshold_coefficient=config['match_set_threshold_coefficient'],
        seed_list=config['seed_list'],
        result_dir=result_dir,
        GA_params=ga_params,
        threshold_evaluation_method=config.get('threshold_evaluation_method', 'lfw_10fold'),
        flip_test=config.get('flip_test', False),
        flip_test_for_masterface=config.get('flip_test_for_masterface', False),
        optimizer_type=config.get('optimizer_type', 'ga'),
        clustering_algorithm=config.get('clustering_algorithm', 'kmeans'),
        matchset_number_of_identities_list=lfw_matchset_ids,
        matchset_instances_per_identity=lfw_matchset_inst,
        matchset_number_of_clusters_list=config['match_set_number_of_clusters_list'],
        matchset_data_lock_weight=config['match_set_distance_lock_balance'],
        source_face=source_face,
        deriveImg_loss_function=resolved_deriveImg_loss_function,
        deriveImg_iterations=config['deriveImg_iterations'],
        clip_to_min=model_output_range[0],
        clip_to_max=model_output_range[1],
        deriveImg_perturbation_limit=config['deriveImg_perturbation_limit'],
        secondary_match_set_images_path=config.get('secondary_match_set_images_path', ''),
        device=device,
        detector=config.get('detector', 'mtcnn'),
        lfw_funneled=config.get('lfw_funneled', True),
        use_lmdb=config.get('use_lmdb', False),
        save_matched_images=config.get('save_matched_images', False),
        matchset_datasets=matchset_datasets,
        unseen_matchset_datasets=unseen_matchset_datasets,
        final_k=config.get('final_k', 1),
        phase2_retinaface_margin=config.get('phase2_retinaface_margin', 100),
        run_phase2=config.get('run_phase2', True),
        phase3_iterations=config.get('phase3_iterations', 0),
        phase3_lr=config.get('phase3_lr', 0.01),
        phase3_perturbation_limit=config.get('phase3_perturbation_limit', 0.0)
    )

def save_configuration(dp_attack, config):
    """
    Save the configuration to a YAML file.
    
    Args:
        dp_attack (DPAttack): DPAttack instance
        config (dict): Configuration to save
    """
    os.makedirs(dp_attack.result_logger.dir_config, exist_ok=True)
    try:
        with open(os.path.join(dp_attack.result_logger.dir_config, 'config.yaml'), 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False, indent=2)
    except Exception as e:
        print(f"Warning: Could not save configuration file: {e}")

def ensure_required_directories():
    """
    Check and create required directories if they don't exist.
    
    Required directories:
    - embedding_datasets
    - image_datasets
    - configs
    - results
    - data/source_faces
    """
    required_dirs = [
        'data/lmdb',
        'data/embeddings',
        'configs',
        'results',
        'data/source_faces',
    ]

    for directory in required_dirs:
        if not os.path.exists(directory):
            try:
                os.makedirs(directory)
                logging.info(f"Created directory: {directory}")
            except OSError as e:
                logging.error(f"Error creating directory {directory}: {e}")
                raise

def main():
    """Main execution function."""
    # Ensure all required directories exist
    ensure_required_directories()

    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Run DodgePersonationAttack with configuration from YAML file")
    parser.add_argument('--config_name', '--config', type=str, required=True, help="YAML Configuration file (without .yaml extension)")
    args = parser.parse_args()
    
    # Load configuration
    config = load_configuration(args.config_name)
    
    # Add default for new image saving flag to ensure backward compatibility
    config.setdefault('save_matched_images', False)
    
    # Load face descriptor model (suppress TensorFlow warnings for DeepFace models)
    try:
        with SuppressStderr():
            face_mapper, face_mapper_unnormalizer, face_mapper_normalizer, model_input_size, model_output_range = \
                load_face_mapper_model(config['model_name'])
        print(f"Successfully loaded model: {config['model_name']}")
        
        # Calculate and save model size
        save_model_size(face_mapper, config['model_name'])
    except Exception as e:
        print(f"Error loading model {config['model_name']}: {str(e)}")
        exit(1)

    # --- Determine Model Type and Load Appropriate DeriveImg Loss Function ---
    is_pytorch_model = isinstance(face_mapper, torch.nn.Module)
    loss_name = config.get('deriveImg_loss_function', 'euclidean') # Default to euclidean if not specified
    assert loss_name in ['euclidean', 'cosine', 'arc_cosine'], "Supported deriveImg loss functions are: euclidean, cosine, arc_cosine"
    selected_loss_function = None

    print(f"Attempting to load loss function '{loss_name}' for {'PyTorch' if is_pytorch_model else 'TensorFlow'} model.")

    try:
        if is_pytorch_model:
            if loss_name == 'euclidean':
                from masterface.loss.euclidean_pt import euclidean_distance as selected_loss_function
            elif loss_name == 'cosine':
                from masterface.loss.cosine_pt import cosine_distance as selected_loss_function
            elif loss_name == 'arc_cosine':
                from masterface.loss.arc_cosine_pt import arc_cosine_distance as selected_loss_function
            else:
                raise ImportError(f"Unsupported PyTorch loss function specified: {loss_name}")
        else: # Assume TensorFlow/Keras compatible
            if loss_name == 'euclidean':
                from masterface.loss.euclidean_tf import loss as selected_loss_function
            elif loss_name == 'cosine':
                from masterface.loss.cosine_tf import loss as selected_loss_function
            elif loss_name == 'arc_cosine':
                from masterface.loss.arc_cosine_tf import loss as selected_loss_function
            else:
                 raise ImportError(f"Unsupported TensorFlow loss function specified: {loss_name}")

        print(f"Successfully loaded loss function: {selected_loss_function.__name__} from {selected_loss_function.__module__}")

    except ImportError as e:
        print(f"Error loading loss function: {e}")
        print("Please ensure the loss function exists in src/loss_functions/ and is named correctly (e.g., euclidean_tf.py, cosine_pt.py).")
        exit(1)
    except Exception as e:
        print(f"An unexpected error occurred during loss function loading: {e}")
        exit(1)
    # --- End Loss Function Loading ---

    # Load source face
    source_face = load_source_face(config['source_face'])
    
    # Setup device based on config (may force CPU if run_phase2=false)
    device = setup_device(config)
    
    # Build the results directory up front so all artifacts go there.
    result_dir = build_result_dir(
        mode="masterface",
        model_name=config['model_name'],
        threshold_type=config.get('use_threshold_type', 'far001_from_below'),
        detector=config.get('detector', 'mtcnn'),
    )
    print(f"Results directory: {result_dir}")

    dp_attack = initialize_dp_attack(
        config=config,
        model_name=config['model_name'],
        face_mapper=face_mapper,
        model_input_size=model_input_size,
        face_mapper_unnormalizer=face_mapper_unnormalizer,
        face_mapper_normalizer=face_mapper_normalizer,
        source_face=source_face,
        model_output_range=model_output_range,
        device=device,
        resolved_deriveImg_loss_function=selected_loss_function,
        result_dir=result_dir,
    )
    
    # Save configuration
    save_configuration(dp_attack, config)
    
    # Move model size file to results directory
    size_file = f'model_size_{config["model_name"]}.txt'
    if os.path.exists(size_file):
        import shutil
        shutil.move(size_file, os.path.join(dp_attack.result_logger.dir_config, 'model_size.txt'))
    
    # Run the attack
    print("Starting training process...")
    start_time = time.time()
    dp_attack.train()
    end_time = time.time()
    
    # Print execution time
    execution_time = end_time - start_time
    print("Training completed successfully.")
    print(f"Total execution time: {execution_time:.2f} seconds ({execution_time/3600:.2f} hours)")
    
    # Clean up GPU memory
    try:
        torch.cuda.empty_cache()
        import tensorflow as tf
        tf.keras.backend.clear_session()
    except:
        pass

if __name__ == "__main__":
    main()


