"""Batched sensor-only 6D tracking. No terrain IDs, contacts or reward ledger.

Requires synchronized world xy/yaw odometry, not commanded velocity. Grid z and
odometry must share a consistent gravity-aligned frame. Old model ABI is opt-in.
"""
import torch


class TerrainTracker:
    def __init__(self,n,device,cfg):
        self.n=n;self.device=device;self.cfg=cfg;self.capacity=6
        def zeros(*shape,dtype=torch.float32):return torch.zeros(shape,device=device,dtype=dtype)
        self.xy=zeros(n,6,2);self.normal=zeros(n,6,2);self.height=zeros(n,6);self.lower=zeros(n,6)
        self.valid=zeros(n,6,dtype=torch.bool);self.count=zeros(n,6,dtype=torch.long)
        self.missing=zeros(n,6,dtype=torch.long);self.ids=zeros(n,6,dtype=torch.long);self.serial=zeros(n,dtype=torch.long)
        self.floor=zeros(n);self.floor_valid=zeros(n,dtype=torch.bool);self.floor_age=zeros(n,dtype=torch.long)
        self.steps=zeros(n,dtype=torch.long)-1
        length=int(cfg.get('perception_delay_steps',2))+1
        self.queue_xy=zeros(n,length,2,2);self.queue_h=zeros(n,length,2)
        self.queue_ids=zeros(n,length,2,dtype=torch.long);self.queue_ok=zeros(n,length,2,dtype=torch.bool)
        self.queue_stamp=zeros(n,length,dtype=torch.long)-100000
        self.last_pose=zeros(n,2);self.last_yaw=zeros(n);self.output=zeros(n,6)
        self.selected_ids=zeros(n,2,dtype=torch.long);self.output_age=zeros(n,dtype=torch.long)

    def reset(self,mask):
        for key in ('xy','normal','height','lower','valid','count','missing','ids','serial','floor','floor_valid','floor_age',
                    'queue_xy','queue_h','queue_ids','queue_ok','last_pose','last_yaw','output','selected_ids','output_age'):
            getattr(self,key)[mask]=0
        self.steps[mask]=-1;self.queue_stamp[mask]=-100000

    def update(self,pool,position,yaw,support_z,support_valid,forward,step,reset=None,noise=None,hold=None):
        if reset is not None:self.reset(reset)
        if bool((self.steps==step).all()):return self.output
        if not torch.isfinite(position).all() or not torch.isfinite(yaw).all():
            raise ValueError('Finite synchronized odometry required for terrain tracking')
        # Reset discontinuous odometry rather than projecting stale tracks after a teleport.
        dy=torch.atan2(torch.sin(yaw-self.last_yaw),torch.cos(yaw-self.last_yaw)).abs()
        jump=(self.steps>=0)&(((position-self.last_pose).norm(dim=1)>.5)|(dy>.7))
        self.reset(jump)
        c,s=torch.cos(yaw),torch.sin(yaw);heading=torch.stack((c,s),1)
        self.missing+=1
        ttl=int(self.cfg.get('hysteresis_frames',2))
        self.valid &= self.missing<=ttl+1
        self.floor_age=torch.where(support_valid,0,self.floor_age+1)
        self.floor=torch.where(support_valid,support_z,self.floor)
        self.floor_valid=(support_valid|self.floor_valid)&(self.floor_age<=ttl)
        used=torch.zeros_like(self.valid);batch=torch.arange(self.n,device=self.device)
        minimum=self.cfg.get('min_step_height',.08)-self.cfg.get('height_valid_tolerance',.002)
        maximum=self.cfg.get('max_step_height',.22)+self.cfg.get('height_valid_tolerance',.002)
        for j in range(pool['valid'].shape[1]):
            x=pool['riser_x'][:,j];y=pool['riser_y'][:,j];h=pool['riser_height'][:,j];lo=pool['riser_lower_world'][:,j]
            world=position+torch.stack((c*x-s*y,s*x+c*y),1)
            ok=pool['valid'][:,j]&torch.isfinite(world).all(1)&torch.isfinite(h)&torch.isfinite(lo)&(h.abs()>=minimum)&(h.abs()<=maximum)
            delta=world[:,None,:]-self.xy
            # Along-edge variation from choosing a different lateral ray must
            # not create another ID for the same physical riser.
            normal_error=(delta*self.normal).sum(2).abs()
            match=self.valid&~used&(normal_error<.12)&(delta.norm(dim=2)<.65)&((h[:,None]-self.height).abs()<.04)&((lo[:,None]-self.lower).abs()<.04)
            score=torch.where(match,normal_error,torch.inf)
            matched=match.any(1);slot=score.argmin(1)
            free=(~self.valid)&~used
            fresh=free.long().argmax(1)
            ok &= matched|free.any(1)
            slot=torch.where(matched,slot,fresh);i=batch[ok];k=slot[ok]
            new=ok&~matched;self.serial+=new.long()
            old_count=self.count[i,k];old_missing=self.missing[i,k]
            self.count[i,k]=torch.where(matched[ok]&(old_missing==1),old_count+1,torch.ones_like(old_count))
            self.ids[i,k]=torch.where(matched[ok],self.ids[i,k],self.serial[ok])
            # Filter world geometry, not moving body-frame distances.
            updated=torch.where(matched[ok,None],.5*self.xy[i,k]+.5*world[ok],world[ok])
            self.xy[i,k]=updated;self.normal[i,k]=heading[ok];self.height[i,k]=h[ok];self.lower[i,k]=lo[ok]
            self.valid[i,k]=True;self.missing[i,k]=0;used[i,k]=True
        # A missed frame breaks unconfirmed consecutive evidence. Previously
        # confirmed identities may survive only the explicit short TTL.
        confirmed=self.count>=int(self.cfg.get('confirmation_frames',2))
        self.count=torch.where((self.missing>0)&~confirmed,0,self.count)
        self.valid &= self.missing<=ttl
        delta=self.xy-position[:,None,:];distance=(delta*heading[:,None,:]).sum(2)
        lateral=(-s[:,None]*delta[:,:,0]+c[:,None]*delta[:,:,1]).abs()
        previous_surface=torch.where(self.height>0,self.lower,self.lower-self.height)
        destination=torch.where(self.height>0,self.lower+self.height,self.lower)
        within=(distance>=self.cfg.get('passed_distance',-.3))&(distance<=self.cfg.get('anticipation_distance_max',1.2))&(lateral<=.55)
        eligible=self.valid&confirmed&within&self.floor_valid[:,None]&((previous_surface-self.floor[:,None]).abs()<=.04)
        # Prefer the nearest ahead among the faces starting at the current plane.
        first=torch.where(eligible,distance,torch.inf).argmin(1);first_ok=eligible.any(1)&forward
        dest=destination[batch,first];fh=self.height[batch,first];fd=distance[batch,first]
        adjacent=self.valid&confirmed&within&((previous_surface-dest[:,None]).abs()<=.04)&(self.height*fh[:,None]>0)&(distance>fd[:,None]+.15)
        second=torch.where(adjacent,distance,torch.inf).argmin(1);second_ok=first_ok&adjacent.any(1)
        indices=torch.stack((first,second),1);mask=torch.stack((first_ok,second_ok),1)
        chosen_xy=self.xy.gather(1,indices[:,:,None].expand(-1,-1,2));chosen_h=self.height.gather(1,indices)
        chosen_id=self.ids.gather(1,indices)
        if noise is None:
            noise=torch.randn(self.n,2,2,device=self.device)
        if hold is None:hold=torch.rand(self.n,device=self.device)<self.cfg.get('frame_hold_probability',.02)
        chosen_h=chosen_h+noise[:,:,0]*self.cfg.get('height_noise_std',.005)
        chosen_xy=chosen_xy+noise[:,:,1,None]*self.cfg.get('distance_noise_std',.01)*heading[:,None,:]
        chosen_h=chosen_h.clamp(-self.cfg.get('max_step_height',.22),self.cfg.get('max_step_height',.22))
        length=self.queue_ok.shape[1];write=step%length;prev=(step-1)%length
        # Hold the previous acquisition, never recursively recycle delayed output.
        stale=self.queue_stamp[:,prev]<step-int(self.cfg.get('perception_delay_steps',2))-ttl
        hold=hold&~stale&(self.steps>=0)
        self.queue_xy[:,write]=torch.where(hold[:,None,None],self.queue_xy[:,prev],chosen_xy)
        self.queue_h[:,write]=torch.where(hold[:,None],self.queue_h[:,prev],chosen_h)
        self.queue_ids[:,write]=torch.where(hold[:,None],self.queue_ids[:,prev],chosen_id)
        self.queue_ok[:,write]=torch.where(hold[:,None],self.queue_ok[:,prev],mask)
        self.queue_stamp[:,write]=torch.where(hold,self.queue_stamp[:,prev],torch.full_like(self.steps,step))
        read=(step-int(self.cfg.get('perception_delay_steps',2)))%length
        xy=self.queue_xy[:,read]-position[:,None,:];d=(xy*heading[:,None,:]).sum(2)
        yy=(-s[:,None]*xy[:,:,0]+c[:,None]*xy[:,:,1]).abs()
        age=step-self.queue_stamp[:,read]
        output_ok=self.queue_ok[:,read]&forward[:,None]&(d>=self.cfg.get('passed_distance',-.3))&(d<=self.cfg.get('anticipation_distance_max',1.2))&(yy<=.55)
        output_ok &= (age<=int(self.cfg.get('perception_delay_steps',2))+ttl)[:,None]
        output_ok[:,1] &= output_ok[:,0]
        h=self.queue_h[:,read]
        self.output=torch.stack((output_ok[:,0].float(),torch.where(output_ok[:,0],h[:,0],0.),torch.where(output_ok[:,0],d[:,0],0.),
                                 output_ok[:,1].float(),torch.where(output_ok[:,1],h[:,1],0.),torch.where(output_ok[:,1],d[:,1],0.)),1)
        self.selected_ids=torch.where(output_ok,self.queue_ids[:,read],0)
        self.output_age=age;self.steps.fill_(step);self.last_pose.copy_(position);self.last_yaw.copy_(yaw)
        return self.output
