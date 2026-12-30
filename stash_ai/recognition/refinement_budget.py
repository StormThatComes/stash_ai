"""One deterministic cue allowance for contact, mask and second-pose retries."""


class Exhausted(Exception):pass


class Budget:
    def __init__(self,image,settings,*,preview=False):
        self.preview = preview
        import weakref
        trace=getattr(image,'_review_phases',None)
        self.review=weakref.ref(trace) if trace is not None and not preview else None
        self.remaining=settings.get('max_retry_jobs_per_cue',16)
        source=getattr(image,'_recognition_pose_source',None)
        signature=getattr(image,'_recognition_cue_signature',None)
        if source and signature:
            total=max(1,len(source[0].cues));cue=signature[0]
            quota,remainder=divmod(settings.get('max_retry_jobs_per_scene',4096),total)
            # Integer ceiling differences sum to exactly the remainder for any resume order.
            def prefix(i):
                return (i*remainder+total-1)//total
            self.remaining=min(self.remaining,quota+prefix(cue+1)-prefix(cue))
            self.quartile = min(3,4*cue//total)
        self.used={};self.skipped={}

    def admit(self,stage,amount=1,record=None):
        from .profiling import pipeline_count
        if self.review and (trace := self.review()) is not None:
            trace.admission(stage,amount,self.remaining)
        if amount>self.remaining:
            self.skipped[stage]=self.skipped.get(stage,0)+amount
            if not self.preview:
                pipeline_count('refinement_budget_skipped_'+stage,amount)
            if hasattr(self, 'quartile'):
                pipeline_count('refinement_skipped_quartile_'+str(self.quartile+1), amount)
            if record is not None:record['retry_skip_reason']='shared_retry_budget'
            return False
        self.remaining-=amount;self.used[stage]=self.used.get(stage,0)+amount
        if not self.preview:
            pipeline_count('refinement_retry_jobs_'+stage,amount)
        return True


def begin(frames,settings):
    for image, *_ in frames:
        state = getattr(image, '_rf_state', None)
        image._recognition_retry_budget = getattr(state, 'retry_budget', None) or Budget(image, settings)


def budget(image,settings):
    current=getattr(image,'_recognition_retry_budget',None)
    if current is None:
        current=image._recognition_retry_budget=Budget(image,settings)
    return current


def mesh_budget(state):
    """Only post-detection Tuner previews carry a separate allowance."""
    return getattr(state, 'mesh_allowance', None) or budget(state.image, state.settings)
