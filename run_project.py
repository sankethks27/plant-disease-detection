"""Prepare data, fit scratch CNN and MobileNetV2 phases, evaluate and generate reports."""
import os,sys,argparse
from pathlib import Path
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2');os.environ.setdefault('TF_NUM_INTRAOP_THREADS','6');os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from prepare import prepare
from model import train
from visualize import main as charts
from explain import main as explain
from summarize import main as summarize
from group_evaluation import main as group_evaluation
from predict import replay
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--cnn-epochs',type=int,default=10);a.add_argument('--head-epochs',type=int,default=8);a.add_argument('--fine-epochs',type=int,default=4)
    x=a.parse_args()
    if min(x.cnn_epochs,x.head_epochs,x.fine_epochs)<1:a.error('Positive epochs required')
    prepare();train(cnn_epochs=x.cnn_epochs,head_epochs=x.head_epochs,fine_epochs=x.fine_epochs);group_evaluation();charts();explain();summarize();print(replay())
