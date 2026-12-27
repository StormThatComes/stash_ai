"""Bounded, owner-thread SAM windows and cross-frame masked pose batches."""
from .profiling import pipeline_timing, pipeline_count, pipeline_max


def refine_many(owner, frames, predictions):
    if len(frames) != len(predictions):
        raise ValueError('PMPose refinement requires one prediction per frame.')
    if frames and getattr(frames[0][0], '_rf_state', None) is not None:
        from .rf_selection import finish
        # The RF workflow already bounds this window by frames and queue bytes.
        # Keep scalar adapters and mask-only runs on their original path.
        if (len(frames) == 1 or not owner.requires_second_pass
                or not getattr(owner.pose, 'supports_masked_batches', False)):
            return [finish(image._rf_state, owner, image, bounds, prediction)
                    for (image, bounds), prediction in zip(frames, predictions)]
        defer, second_pass = _masked_batches(owner)
        results = [finish(image._rf_state, owner, image, bounds, prediction, defer=defer)
                   for (image, bounds), prediction in zip(frames, predictions)]
        second_pass()
        for (image, bounds), original, result in zip(frames, predictions, results):
            owner.finish_maskless(image, bounds, original, result[:3], result[3])
        return results
    if any(hasattr(image, '_rf_overflow') for image, _ in frames):
        from .rf_overflow import remeasure
        rows = [remeasure(image._rf_overflow, image, bounds, prediction)
                if hasattr(image, '_rf_overflow') else (prediction, {})
                for (image, bounds), prediction in zip(frames, predictions)]
        results = _ordinary(owner, frames, [r[0] for r in rows])
        for result, (_, trace) in zip(results, rows, strict=True):
            for i, reason in trace.items():
                result[3][i]['rf_overflow_pose'] = reason
        return results
    return _ordinary(owner, frames, predictions)


def _ordinary(owner, frames, predictions):
    if not callable(getattr(owner.segmenter, 'predict_frames', None)):
        return [owner.refine(image, bounds, prediction) for (image,bounds),prediction in zip(frames,predictions)]
    results, window, charge = [], [], 0

    def flush():
        if not window:
            return
        pipeline_max('refinement_window_bytes', sum(item[3] for item in window))
        plans = [owner._plan(bounds,prediction,image) for (image,bounds),prediction,_,_ in window]
        requests, positions = [], []
        for position, (((image,bounds),prediction,_,_),plan) in enumerate(zip(window,plans)):
            minimum = owner.settings['min_prompt_points']
            from .prompt_recovery import prompt_points
            xy = prompt_points(prediction[0], plan[1])
            prompts = [owner._prompts(bounds, xy, plan[2], i, indices[:plan[1][i].get('prompt_minimum', minimum)])
                       for i, indices, _ in plan[3]]
            if prompts:
                positions.append(position)
                requests.append((image,[(positive,negative) for positive,_,negative in prompts]))
        reuse = getattr(owner.segmenter, 'refine_frames', None)
        use_features = bool(requests and callable(reuse))
        if use_features:
            by_request = {id(item[1]): pos for item, pos in zip(requests, positions)}
            def process(prompts, initial, decoder):
                pos = by_request[id(prompts)]
                (image,bounds),prediction,_,_ = window[pos]
                # A retried encoder batch must start from pristine decision records.
                old = plans[pos]
                from copy import deepcopy
                plan = (old[0],deepcopy(old[1]),old[2],old[3])
                if len(initial) != len(plan[3]):
                    raise ValueError('SAM returned an invalid refinement prompt count.')
                return plan, list(owner.candidates(image,bounds,prediction,plan,initial,decoder))
            masks = reuse(requests,process)
        else:
            masks = owner.segmenter.predict_frames(requests) if requests else []
        if len(masks) != len(requests):
            raise ValueError('SAM returned an invalid refinement frame count.')
        by_frame = dict(zip(positions,masks))
        defer, second_pass = _masked_batches(owner)

        for position,(((image,bounds),prediction,_,_),plan) in enumerate(zip(window,plans)):
            values=by_frame.pop(position,[])
            if use_features and position in positions:
                plan, selected = values
                results.append(owner.refine(image,bounds,prediction,plan=plan,selected=selected,defer=defer))
                continue
            if len(values)!=len(plan[3]):
                raise ValueError('SAM returned an invalid refinement prompt count.')
            results.append(owner.refine(image,bounds,prediction,plan=plan,masks=values,defer=defer))
        second_pass()
        for ((image,bounds),original,_,_),result in zip(window,results[-len(window):]):
            owner.finish_maskless(image,bounds,original,result[:3],result[3])
        window.clear()

    for index,(frame,prediction) in enumerate(zip(frames,predictions)):
        image,bounds=frame
        # Cover raw + cleaned masks, packed overlap copies and pending masks.
        # Image inputs remain caller-owned. GPU features use adaptive SAM batches.
        amount=4*image.width*image.height*len(bounds)
        if window and (len(window)>=owner.frame_batch_size or charge+amount>owner.queue_bytes):
            flush();charge=0
        if amount>owner.queue_bytes:
            pipeline_count('refinement_scalar_budget_fallbacks')
            results.append(owner.refine(image,bounds,prediction))
        else:
            window.append((frame,prediction,index,amount));charge+=amount
    flush()
    return results


def _masked_batches(owner):
    """Share one bounded second-pass queue across a prepared mask window."""
    pending, people = [], 0

    def second_pass():
        nonlocal people
        if not pending:
            return
        if not getattr(owner,'requires_second_pass',True) or not getattr(owner.pose,'supports_masked_batches',False):
            for image,jobs,result,records,original in pending:
                owner._second_pass(image,jobs,result,records,original)
            pending.clear();people=0
            return
        with pipeline_timing('pmpose_masked_second_pass'):
            predicted = owner.pose.predict_many([(image,[box for _,box,_,_ in jobs],
                owner.masked_inputs(image,jobs,original)) for image,jobs,_,_,original in pending])
            if len(predicted) != len(pending):
                raise ValueError('PMPose returned an invalid masked frame count.')
            for (image,jobs,result,records,original),prediction in zip(pending,predicted):
                from . import detection_phases as phases
                phases.masked_pose(image, jobs, prediction)
                owner._apply_second_pass(jobs,result,records,original,prediction)
                phases.refined_pose(image, 'After refinement acceptance / joint fusion', result, records)
        pipeline_count('pmpose_second_pass_people',people)
        pipeline_count('pmpose_second_pass_batches')
        pipeline_max('pmpose_second_pass_batch_max',people)
        pending.clear(); people=0

    def defer(image,jobs,result,records,original):
        nonlocal people
        offset=0
        while offset<len(jobs):
            take=min(owner.pose.batch_size-people,len(jobs)-offset)
            pending.append((image,jobs[offset:offset+take],result,records,original))
            people+=take;offset+=take
            if people>=owner.pose.batch_size:
                second_pass()

    return defer, second_pass
