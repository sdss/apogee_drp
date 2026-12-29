import copy
import numpy as np
import os
import sys
import shutil
from glob import glob
import pdb
import time
import traceback

from dlnpyutils import utils as dln
from . import apload
from astropy.io import fits
from astropy.table import Table

import subprocess
#from slurm import queue as pbsqueue
#from slurm.models import Job,Member
from os import getlogin, getuid, getgid, makedirs, chdir
from pwd import getpwuid
from grp import getgrgid
from datetime import datetime,timezone
import string
import random
import traceback

SLURMDIR = '/scratch/general/nfs1/'

def genkey(n=20):
    characters = string.ascii_lowercase + string.digits
    key =  ''.join(random.choice(characters) for i in range(n))
    return key

def slurmstatus(label,jobid,username=None):
    """
    Get status of the job from the slurm queue
    """

    if username is None:
        username = getpwuid(getuid())[0]
    slurmdir = SLURMDIR+username+'/slurm/'
    
    # Check if the slurm job is still running
    #  this will throw an exception if the job finished already
    #  slurm_load_jobs error: Invalid job id specified
    try:
        # previously long jobnames got truncated, make sure to get the full name
        form = 'jobid,jobname%30,partition%30,account,alloccpus,state,exitcode,nodelist'
        res = subprocess.check_output(['sacct','-u',username,'-j',str(jobid),'--allclusters','--format='+form])
    except:
        print('Failed to get Slurm status')
        #traceback.print_exc()
        return []
    if type(res)==bytes: res=res.decode()
    lines = res.split('\n')
    # remove first two lines
    lines = lines[2:]
    # only keep lines with the label in it
    lines = [l for l in lines if ((l.find(label)>-1) and (l.find(str(jobid))>-1))]
    # JobID    JobName  Partition    Account  AllocCPUS      State ExitCode
    out = np.zeros(len(lines),dtype=np.dtype([('JobID',str,30),('JobName',str,30),('Partition',str,30),
                                              ('Account',str,30),('AllocCPUS',int),('State',str,30),
                                              ('ExitCode',str,20),('Nodelist',str,30),('done',bool)]))
    # Each node gets its own line/row
    for i in range(len(lines)):
        dum = lines[i].split()
        out['JobID'][i] = dum[0]
        out['JobName'][i] = dum[1]
        out['Partition'][i] = dum[2]
        out['Account'][i] = dum[3]
        out['AllocCPUS'][i] = int(dum[4])
        out['State'][i] = dum[5]
        out['ExitCode'][i] = dum[6]
        out['Nodelist'][i] = dum[7]        
        if dum[5] == 'COMPLETED' or dum[5]=='TIMEOUT' or dum[5]=='CANCELLED':
            out['done'][i] = True

    return out

def taskstatus(label,key,username=None):
    """
    Return tasks that completed
    """

    if username is None:
        username = getpwuid(getuid())[0]
    slurmdir = SLURMDIR+username+'/slurm/'
    jobdir = slurmdir+label+'/'+key+'/'
    
    # Get number of tasks
    ntasks = dln.readlines(jobdir+label+'.ntasks')
    ntasks = int(ntasks[0])
    
    # Load the task inventory
    #tasks = Table.read(jobdir+label+'_inventory.txt',names=['task','node','proc'],format='ascii')

    # Check the log files
    outfiles = glob(jobdir+'*'+label+'_*.out*')
    # Load the files
    tasknum = 0
    completedtasks = []
    for i in range(len(outfiles)):
        lines = dln.readlines(outfiles[i])
        # Get the "completed" lines
        clines = [l for l in lines if l.find('ompleted')>-1]
        for j in range(len(clines)):
            # Task 127 node01 proc64 Completed Sun Oct 16 19:30:01 MDT 2022
            dum = clines[j].split()
            taskid = dum[1]
            nodeid = dum[2][4:]
            procid = dum[3][4:]
            stat = [taskid,nodeid,procid]
            completedtasks += [stat]
            tasknum += 1

    if len(completedtasks):
        tstatus = np.zeros(len(completedtasks),dtype=np.dtype([('task',int),('node',int),('proc',int),('done',bool)]))
        for i,stat in enumerate(completedtasks):
            tstatus['task'][i] = stat[0]
            tstatus['node'][i] = stat[1]   # node01
            tstatus['proc'][i] = stat[2]   # proc54
            tstatus['done'][i] = True
    else:
        tstatus = []
    
    return tstatus
    
def status(label,key,jobid,username=None):
    """
    Return the status of a job.
    """

    if username is None:
        username = getpwuid(getuid())[0]
    slurmdir = SLURMDIR+username+'/slurm/'
    jobdir = slurmdir+label+'/'+key+'/'
    
    # Check if the slurm job is still running
    state = slurmstatus(label,jobid)
    if len(state)==0:
        return None,None,None
    node = len(state)
    ndone = np.sum(state['done'])
    noderunning = node-ndone
    # Get number of tasks
    ntasks = dln.readlines(jobdir+label+'.ntasks')
    ntasks = int(ntasks[0])
    # Check how many tasks have completed
    tstatus = taskstatus(label,key)
    ncomplete = len(tstatus)
    taskrunning = ntasks-ncomplete
    percent = 100*ncomplete/ntasks
    return noderunning,taskrunning,percent
    
def _call_progress(on_progress,taskids,logger):
    """ Call an on_progress callback; log and carry on if it raises."""
    if len(taskids)==0:
        return
    try:
        on_progress(sorted(taskids))
    except Exception:
        logger.info('on_progress callback failed:\n'+traceback.format_exc())


def queue_wait(label,key,jobid,sleeptime=60,logger=None,verbose=True,
               on_progress=None,progress_interval=300):
    """
    Wait until the job is done

    Parameters
    ----------
    label : str
       Job label.
    key : str
       Job key (from submit()).
    jobid : str
       Slurm job ID.
    sleeptime : float, optional
       Seconds between status checks.  Default is 60.
    logger : logger, optional
       Logging object.
    verbose : bool, optional
       Log the progress.  Default is True.
    on_progress : function, optional
       Called as on_progress(taskids) with the task IDs (1..ntasks, the
         row order of the tasks table given to submit(), plus one) that
         completed since the last call, at most every progress_interval
         seconds.  After the job ends it is called once more with every
         task not yet passed on, including tasks that never logged
         "Completed" (killed, timed out, out of memory).  "Completed" means
         the task ended, not that it succeeded.  Each task ID is passed on
         exactly once.  If the callback raises an error, it is logged and
         the wait carries on.
    progress_interval : float, optional
       Minimum seconds between on_progress calls.  Default is 300.

    """

    if logger is None:
        logger = dln.basiclogger()

    username = getpwuid(getuid())[0]
    slurmdir = SLURMDIR+username+'/slurm/'
    jobdir = slurmdir+label+'/'+key+'/'

    # Get number of tasks
    ntasks = dln.readlines(jobdir+label+'.ntasks')
    ntasks = int(ntasks[0])

    # Default state
    state = np.zeros(1,dtype=np.dtype([('JobID',str,30),('JobName',str,30),('Partition',str,30),
                                       ('Account',str,30),('AllocCPUS',int),('State',str,30),
                                       ('ExitCode',str,20),('Nodelist',str,30),('done',bool)]))
    
    # While loop
    done = False
    count = 0
    passed = set()       # task IDs already given to on_progress
    pending = set()      # completed but not yet given
    lastcall = time.time()
    while (done==False):
        time.sleep(sleeptime)
        # Check that state
        noderunning,taskrunning,percent = status(label,key,jobid)
        # Check how many tasks have completed
        tstatus = taskstatus(label,key)
        ncomplete = len(tstatus)
        nleft = ntasks-ncomplete
        # Stream the newly completed tasks to the callback
        if on_progress is not None:
            if ncomplete>0:
                pending |= set(int(t) for t in tstatus['task']) - passed
            if len(pending)>0 and time.time()-lastcall >= progress_interval:
                _call_progress(on_progress,pending,logger)
                passed |= pending
                pending = set()
                lastcall = time.time()
        if noderunning is not None:
            # Check if the slurm job is still running
            state = slurmstatus(label,jobid)
            node = len(state)
            ndone = np.sum(state['done'])
            noderunning = node-ndone
            taskrunning = ntasks-ncomplete
            percent = 100*ncomplete/ntasks
            if verbose:
                logger.info('percent complete = %2d   %d / %d tasks' % (percent,ntasks-taskrunning,ntasks))
        else:
            # It claims to not be running
            percent = 100*ncomplete/ntasks
            if verbose:
                logger.info('NOT Running  percent complete = %2d   %d / %d tasks' % (percent,ncomplete,ntasks))                
                
        # Are we done
        #  if the slurm job was canceled then we need to stop even if some tasks are not done yet
        if noderunning==0 or taskrunning==0 or nleft==0:
            done = True

    # Final call with every task not passed on yet (incl. never "Completed")
    if on_progress is not None:
        _call_progress(on_progress,set(range(1,ntasks+1))-passed,logger)

    # Check Slurm exit status for failure
    # Slurm exit codes:
    # 0 -> success
    # non-zero -> failure
    # Exit code 1 indicates a general failure
    # Exit code 2 indicates incorrect use of shell builtins
    # Exit codes 3-124 indicate some error in job (check software exit codes)
    # Exit code 125 indicates out of memory
    # Exit code 126 indicates command cannot execute
    # Exit code 127 indicates command not found
    # Exit code 128 indicates invalid argument to exit
    # Exit codes 129-192 indicate jobs terminated by Linux signals
    # For these, subtract 128 from the number and match to signal code
    # Enter kill -l to list signal codes
    # Enter man signal for more information
    if state['ExitCode'][0] == '0:0':
        logger.info('Slurm job succeeded')
    else:
        msg = 'Slurm job failed with State='+str(state['State'][0])
        msg += ' and ExitCode='+str(state['ExitCode'][0])
        logger.info(msg)
        
def submit(tasks,label,nodes=5,cpus=64,alloc='sdss-np',qos='sdss-fast',shared=True,walltime='336:00:00',
           notification=False,memory=7500,numpy_num_threads=2,stagger=True,ppn=None,key=None,
           verbose=True,logger=None):
    """
    Submit a bunch of jobs

    tasks : table
      Table with the information on the tasks.  Must have columns of:
        cmd, outfile, errfile, dir (optional)

    """

    if logger is None:
        logger = dln.basiclogger()

    if alloc=='sdss-kp':
        if ppn is not None:
            ppn = np.minimum(ppn,16)
        else:
            ppn = 16
        memory = np.minimum(memory,3750)
    else:
        if ppn is not None:
            ppn = np.minimum(ppn,64)
        else:
            ppn = 64
        #memory = np.minimum(memory,7500)
        if memory>7500:
            logger.info(str(memory)+' is a lot of memory.  You may hit the limit.')
    slurmpars = {'nodes':nodes, 'alloc':alloc, 'ppn':ppn, 'qos':qos, 'shared':shared,
                 'cpus':cpus, 'walltime':walltime, 'notification':False}

    username = getpwuid(getuid())[0]
    slurmdir = SLURMDIR+username+'/slurm/'
    if os.path.exists(slurmdir)==False:
        os.makedirs(slurmdir,exist_ok=True)

    # Generate unique key
    if key is None:
        key = genkey()
    if verbose:
        logger.info('key = '+key)
    # make sure it doesn't exist yet

    # job directory
    jobdir = slurmdir+label+'/'+key+'/'
    if os.path.exists(jobdir)==False:
        os.makedirs(jobdir,exist_ok=True)

    # notchpeak can do shared, but kingspeak cannot
    if alloc=='sdss-np' and shared:
        partition = 'sdss-np'
    elif alloc=='sdss-np' and shared==False:
        partition = 'sdss-np'
        memory = 0   # this will give you the whole node
    else:
        partition = alloc
    if qos=='sdss-fast':
        account = alloc+'-fast'
    else:
        account = alloc
        
    # Start .slurm files

    # nodeXX.slurm that sources the procXX.slurm files    
    # nodeXX_procXX.slurm files with the actual commands in them

    # Figure out number of tasks per cpu
    ntasks = len(tasks)

    # Add column to tasks table
    if isinstance(tasks,Table)==False:
        tasks = Table(tasks)
    tasks['task'] = -1
    tasks['node'] = -1
    tasks['proc'] = -1
    
    # Parcel out the tasks to the nodes+procs
    #  -try to use as many cpus as possible
    #  -loop over all the nodes+procs until we've
    #    exhausted all of the tasks
    count = 0
    while (count<ntasks):
        for i in range(nodes):
            node = i+1
            for j in range(ppn):
                proc = j+1
                if count>=ntasks: break
                tasks['task'][count] = count+1
                tasks['node'][count] = node
                tasks['proc'][count] = proc
                count += 1
                
    # Node loop
    node_index = dln.create_index(tasks['node'])    
    tasknum = 0
    inventory = []
    for i in range(len(node_index['value'])):
        nind = node_index['index'][node_index['lo'][i]:node_index['hi'][i]+1]
        nind = np.sort(nind)
        node = node_index['value'][i]
        nodefile = 'node%02d.slurm' % node
        nodename = 'node%02d' % node        
        # Number of proc files
        proc_index = dln.create_index(tasks['proc'][nind])
        nproc = len(proc_index['value'])

        # Create the lines
        lines = []
        lines += ['#!/bin/bash']
        lines += ['# Auto-generated '+datetime.now().ctime()+' -- '+label+' ['+nodefile+']']
        lines += ['#SBATCH --account='+account]
        lines += ['#SBATCH --partition='+partition]
        lines += ['#SBATCH --nodes=1']
        lines += ['#SBATCH --ntasks='+str(nproc)]
        lines += [' ']
        lines += ['#SBATCH --mem-per-cpu='+str(memory)]
        lines += [' ']
        lines += ['#SBATCH --time='+walltime]
        lines += ['#SBATCH --job-name='+label]
        lines += ['#SBATCH --output='+label+'_%j.out']
        lines += ['#SBATCH --err='+label+'_%j.err']
        lines += ['# ------------------------------------------------------------------------------']
        lines += ['export OMP_NUM_THREADS=2']
        lines += ['export OPENBLAS_NUM_THREADS=2']
        lines += ['export MKL_NUM_THREADS=2']
        lines += ['export VECLIB_MAXIMUM_THREADS=2']
        lines += ['export NUMEXPR_NUM_THREADS=2']
        lines += ['# ------------------------------------------------------------------------------']
        lines += ['export CLUSTER=1']
        lines += [' ']
        for j in range(nproc):
            proc = proc_index['value'][j]
            procfile = 'node%02d_proc%02d.slurm' % (node,proc)
            lines += ['source '+jobdir+procfile+' &']
        lines += ['wait']
        lines += ['echo "Done"']
        if verbose:
            logger.info('Writing '+jobdir+nodefile)
        dln.writelines(jobdir+nodefile,lines)
        
        # Create the proc files
        for j in range(nproc):
            proc = proc_index['value'][j]
            pind = proc_index['index'][proc_index['lo'][j]:proc_index['hi'][j]+1]   # proc index, subset of nind
            pind = np.sort(pind)
            procname = 'proc%02d' % proc
            procfile = 'node%02d_proc%02d.slurm' % (node,proc)
            lines = []
            lines += ['# Auto-generated '+datetime.now().ctime()+' -- '+label+' ['+procfile+']']
            if stagger:
                lines += ['sleep '+str(int(np.ceil(np.random.rand()*20)))]
            lines += ['cd '+jobdir]            
            # Loop over the tasks
            for k in range(len(pind)):
                tind = nind[pind][k]   # task index into "tasks" table
                lines += ['# ------------------------------------------------------------------------------']
                lines += ['echo "Running task '+str(tasks['task'][tind])+' '+nodename+' '+procname+'" `date`']                
                if 'dir' in tasks.colnames:
                    lines += ['cd '+tasks['dir'][tind]]
                cmd = tasks['cmd'][tind]+' > '+tasks['outfile'][tind]+' 2> '+tasks['errfile'][tind]
                lines += [cmd]
                lines += ['echo "Task '+str(tasks['task'][tind])+' '+nodename+' '+procname+' Completed" `date`']
                lines += ['echo "Done"']
                if os.path.exists(os.path.dirname(tasks['outfile'][tind]))==False:  # make sure output directory exists
                    try:
                        os.makedirs(os.path.dirname(tasks['outfile'][tind]),exist_ok=True)
                    except:
                        logger.info('Problems making directory '+os.path.dirname(tasks['outfile'][tind]))
                inventory += [str(tasks['task'][tind])+' '+str(node)+' '+str(proc)]
                tasknum += 1
            lines += ['cd '+jobdir]                            
            if verbose:
                logger.info('Writing '+jobdir+procfile)
            dln.writelines(jobdir+procfile,lines)

    # Create the "master" slurm file
    masterfile = label+'.slurm'
    lines = []
    lines += ['#!/bin/bash']
    lines += ['# Auto-generated '+datetime.now().ctime()+' ['+masterfile+']']
    lines += ['#SBATCH --account='+account]
    lines += ['#SBATCH --partition='+partition]
    lines += ['#SBATCH --nodes=1']
    lines += ['#SBATCH --ntasks='+str(nproc)]
    lines += [' ']
    lines += [' ']
    lines += ['#SBATCH --mem-per-cpu='+str(memory)]
    lines += [' ']
    lines += ['#SBATCH --time='+walltime]
    lines += ['#SBATCH --array=1-'+str(nodes)]
    lines += ['#SBATCH --job-name='+label]
    lines += ['#SBATCH --output='+label+'_%A[%a].out']
    lines += ['#SBATCH --err='+label+'_%A[%a].err']
    lines += ['# ------------------------------------------------------------------------------']
    lines += ['export OMP_NUM_THREADS=2']
    lines += ['export OPENBLAS_NUM_THREADS=2']
    lines += ['export MKL_NUM_THREADS=2']
    lines += ['export VECLIB_MAXIMUM_THREADS=2']
    lines += ['export NUMEXPR_NUM_THREADS=2']
    lines += ['# ------------------------------------------------------------------------------']
    lines += ['SBATCH_NODE=$( printf "%02d']
    lines += ['" "$SLURM_ARRAY_TASK_ID" )']
    lines += ['source '+jobdir+'node${SBATCH_NODE}.slurm']
    if verbose:
        logger.info('Writing '+jobdir+masterfile)
    dln.writelines(jobdir+masterfile,lines)

    # Write the number of tasks
    dln.writelines(jobdir+label+'.ntasks',ntasks)

    # Write the inventory file
    dln.writelines(jobdir+label+'_inventory.txt',inventory)

    # Write the tasks list
    tasks.write(jobdir+label+'_tasks.fits',overwrite=True)
    # Write the list of logfiles
    dln.writelines(jobdir+label+'_logs.txt',list(tasks['outfile']))
    
    # Now submit the job
    if verbose:
        logger.info('Submitting '+jobdir+masterfile)
    # Change to the job directory, because that's where the outputs will go
    curdir = os.path.abspath(os.curdir)
    os.chdir(jobdir)
    # Sometimes sbatch can fail for some reason
    #  if that happens, retry
    scount = 0
    success = False
    res = ''
    while (success==False) and (scount < 30):
        if scount>0:
            logger.info('Trying to submit to SLURM again')
        try:
            res = subprocess.check_output(['sbatch',jobdir+masterfile])
            success = True
        except:
            logger.info('Submitting job to SLURM failed with sbatch.')
            success = False
            tb = traceback.format_exc()
            logger.info(tb)
            if scount<10:
                time.sleep(60)    # 1 min wait time
            elif scount>=10 and scount<20:
                time.sleep(300)   # 5 min wait time
            else:
                time.sleep(1800)  # 30 min wait time       
        scount += 1
    os.chdir(curdir)   # move back
    if type(res)==bytes: res = res.decode()
    res = res.strip()  # remove \n
    if verbose:
        logger.info(res)
    # Get jobid
    #  Submitted batch job 5937773 on cluster notchpeak
    jobid = res.split()[3]

    if verbose:
        logger.info('key = '+key)
        logger.info('job directory = '+jobdir)
        logger.info('jobid = '+jobid)
        
    return key,jobid


class Task(object):

    def __init__(self,cmd,outfile,errfile,directory=None):
        self.cmd = cmd
        self.outfile = outfile
        self.errfile = errfile
        self.directory = directory
        self.id = None
        self.done = None
        
class Queue(object):

    def __init__(self,label,nodes=5,alloc='sdss-np',shared=True,walltime='336:00:00',
                 notification=False,memory=7500,numpy_num_threads=2,verbose=True,logger=None):
        self.label = label
        self.nodes = nodes        
        self.tasks = []
        self.alloc = alloc
        self.shared = shared
        self.walltime = walltime
        self.notification = notification
        self.memory = memory
        self.numpy_num_thread = numpy_num_thread
        self.verbose = verbose
        if logger is None:
            logger = dln.basiclogger()
        self.logger = logger
        username = getpwuid(getuid())[0]
        self.user = username
        self.slurmdir = SLURMDIR+username+'/slurm/'
        self.jobid = None
        self.jobdir = None        
        self.submitted = False
        # Generated key
        self.key = genkey()

    def __repr__(self):
        self.logger.info('label = %d' % self.label)
        self.logger.info('user = %d' % self.user)
        self.logger.info('key = %s' % self.key)        
        self.logger.info('nodes = %d' % self.nodes)
        self.logger.info('alloc = %s' % self.alloc)
        self.logger.info('shared = %s' % self.shared)
        self.logger.info('walltime = %s' % self.walltime)
        self.logger.info('notification = %s' % self.notification)
        self.logger.info('memory = %s' % str(self.memory))
        self.logger.info('numpy_num_thread = %s' % str(self.numpy_num_thread))
        self.logger.info('verbose = %s' % self.verbose)
        self.logger.info('Ntasks = %d' % self.ntasks)
        self.logger.info('submitted = %s' % self.submitted)
        if self.submitted:
            self.logger.info('jobid = %d' % self.jobid)
            self.logger.info('jobdir = %s' % self.jobdir)
        
    @property
    def ntasks(self):
        return len(self.tasks)

    def append(self,cmd,outfile,errfile,directory=None):
        t = Task(cmd,outfile,errfile,directory=directory)
        t.id = self.ntasks+1
        self.tasks.append(t)

    def submit(self):
        pass

    def taskstatus(self):
        if self.submitted==False:
            print('Not submitted yet')
            return None
        tstatus = taskstatus(self.label,self.key)
        ntask = len(tstatus)
        ndone = np.sum(tstatus['done'])
        percent = 100*ndone/ntask
        return ndone, percent
        
    def slurmstatus(self):
        if self.submitted==False:
            print('Not submitted yet')
            return None
        state = slurmstatus(self.label,self.jobid)
        node = len(state)
        ndone = np.sum(state['done'])
        noderunning = node-ndone
        percent = 100*noderunning/node
        return ndone, percent
        
    def status(self):
        if self.submitted==False:
            print('Not submitted yet')
            return None
        return status(self.label,self.key,self.jobid)

    def kill(self):
        """ Kill the slurm jobs"""
        pass    
