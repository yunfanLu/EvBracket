import json
import os
import yaml
from absl import app, flags, logging
from absl.logging import info
from easydict import EasyDict
from seeme.core.launch import ParallelLaunch
FLAGS = flags.FLAGS
flags.DEFINE_string('yaml_file', None, 'The config file.')
flags.DEFINE_string('RESUME_PATH', None, 'The RESUME.PATH.')
flags.DEFINE_string('RESUME_TYPE', None, 'The RESUME.PATH.')
flags.DEFINE_boolean('RESUME_SET_EPOCH', None, 'Resume epoch, optimizer and scheduler from checkpoint.')
flags.DEFINE_boolean('RESUME_STRICT', True, 'The RESUME_STRICT.')
flags.DEFINE_boolean('TEST_ONLY', False, 'The test only.')
flags.DEFINE_boolean('VISUALIZE', False, 'The visualization switch.')
flags.DEFINE_boolean('PREDICTION_ONLY', None, 'Save only prediction.png when visualizing; override VISUALIZATION.PREDICTION_ONLY.')
flags.DEFINE_integer('TRAIN_BATCH_SIZE', None, 'The train batch size.')
flags.DEFINE_integer('VAL_BATCH_SIZE', None, 'The test batch size.')

def init_config(yaml_path):
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    os.makedirs(FLAGS.log_dir, exist_ok=True)
    logging.set_verbosity(logging.DEBUG)
    info(f'log_dir: {FLAGS.log_dir}')
    logging.get_absl_handler().use_absl_log_file()
    config['SAVE_DIR'] = FLAGS.log_dir
    if FLAGS.RESUME_PATH:
        config['RESUME']['PATH'] = FLAGS.RESUME_PATH
        config['RESUME']['TYPE'] = FLAGS.RESUME_TYPE
        if FLAGS.RESUME_SET_EPOCH is not None:
            config['RESUME']['SET_EPOCH'] = FLAGS.RESUME_SET_EPOCH
    config['VISUALIZE'] = FLAGS.VISUALIZE
    if FLAGS.PREDICTION_ONLY is not None:
        config.setdefault('VISUALIZATION', {})
        if config['VISUALIZATION'] is None:
            config['VISUALIZATION'] = {}
        config['VISUALIZATION']['PREDICTION_ONLY'] = FLAGS.PREDICTION_ONLY
    if FLAGS.TRAIN_BATCH_SIZE:
        info(f'Update TRAIN_BATCH_SIZE to {FLAGS.TRAIN_BATCH_SIZE}')
        config['TRAIN_BATCH_SIZE'] = FLAGS.TRAIN_BATCH_SIZE
    if FLAGS.VAL_BATCH_SIZE:
        info(f'Update VAL_BATCH_SIZE to {FLAGS.VAL_BATCH_SIZE}')
        config['VAL_BATCH_SIZE'] = FLAGS.VAL_BATCH_SIZE
    if FLAGS.TEST_ONLY:
        config['TEST_ONLY'] = FLAGS.TEST_ONLY
    config['RESUME_STRICT'] = FLAGS.RESUME_STRICT
    info(f'Launch Config: {json.dumps(config, indent=4, sort_keys=True)}')
    return EasyDict(config)

def main(args):
    config = init_config(FLAGS.yaml_file)
    launcher = ParallelLaunch(config)
    launcher.run()
if __name__ == '__main__':
    app.run(main)
