"""进程内有界评测任务队列；单 worker 串行执行，避免基线并发覆盖。"""
import asyncio
import copy
import time
import uuid

class EvaluationJobs:
    def __init__(self, capacity=8, retained=50, timeout=1800):
        self.capacity, self.retained, self.timeout = capacity, retained, timeout
        self.jobs = {}
        self.tasks = set()
        self.lock = asyncio.Lock()

    # 提交任务
    def submit(self, runner):
        # 统计状态为 queued 或 running 的任务数。达到 8 个时就满
        if sum(
            j['status'] in ('queued', 'running') 
            for j in self.jobs.values()
        ) >= self.capacity:
            raise RuntimeError('评测队列已满，请稍后再试')
        # 清理旧任务记录。运行中或排队中的任务不会被删除。
        for key in list(self.jobs):
            if len(self.jobs) < self.retained:
                break
            if self.jobs[key]['status'] not in ('queued', 'running'):
                del self.jobs[key]
        # 生成唯一的 job_id，并记录初始状态
        job = dict(
            job_id=uuid.uuid4().hex, 
            status='queued', 
            completed=0, 
            total=0,
            created_at=time.time(),   
            result=None, 
            error=None
        )
        # 先保存任务记录，再创建 asyncio 后台任务
        self.jobs[job['job_id']] = job
        task = asyncio.create_task(self._execute(job, runner))
        # 把任务对象放进 tasks 集合；任务结束时，回调会把它从集合中移除。
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        # 提交后立刻返回这条任务记录的副本。此时任务通常还是 queued，并不代表评测已经结束
        return self.get(job['job_id'])

    # 查询任务，按 ID 查任务，并返回一份深拷贝
    def get(self, job_id):
        return copy.deepcopy(self.jobs.get(job_id))

    # 
    async def _execute(self, job, runner):
        try:
            async with self.lock:
                job['status'] = 'running'
                def progress(completed, total):
                    job.update(completed=completed, total=total)
                job['result'] = await asyncio.wait_for(runner(progress), self.timeout)
                job['status'] = 'completed'
        except asyncio.CancelledError:
            job.update(status='cancelled', error='服务关闭，评测任务已取消')
            raise
        except asyncio.TimeoutError:
            job.update(status='failed', error='评测超过任务时间上限')
        except Exception as ex:
            job.update(status='failed', error=f'评测执行失败：{type(ex).__name__}')
        finally:
            job['finished_at'] = time.time()

    async def close(self):
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
