"""Explicitly synthetic Kinect data for UI demonstrations and hardware-free tests."""
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .shared_calibration import grid_points
from .storage import Frame, FREENECT_CAMERA_FRAME, FREENECT_MAPPING, V2_CAMERA_FRAME, V2_MAPPINGS, save_frame
from .sensors import camera_type
from .transforms import RigidTransform


class SimulatedAcquisition:
    synthetic = True

    def __init__(self):
        self.connected = '1'
        self.all_connected = False
        self.movement = {}

    def devices(self):
        slots=('1','2','3','4') if self.all_connected else (self.connected,) if self.connected else ()
        return [dict(index=i,sensor_id='DEMO-'+slot,backend='synthetic') for i,slot in enumerate(slots)]

    def connect(self, camera_id):
        if camera_id=='all':
            self.all_connected=True
            return
        if camera_id not in ('','1','2','3','4'):
            raise ValueError('Choose a synthetic camera slot')
        self.all_connected=False
        self.connected=camera_id

    def move(self, camera_id):
        self.movement[camera_id]=self.movement.get(camera_id,0)+1

    def pose(self, camera_id):
        n=int(camera_id)-1
        move=self.movement.get(camera_id,0)
        rotation=Rotation.from_euler('xyz',[n*2,8+n*3,n*72+move*6],degrees=True).as_matrix()
        translation=np.array([.057+n*.009+move*.014,.057-move*.012,0])-rotation@np.array([0,0,1.])
        return RigidTransform(rotation,translation)

    def capture(self, directory, pose_id, pairs, expected_sensor_id=None, context=None, progress=None):
        devices=self.devices()
        if not devices or expected_sensor_id and not any(d['sensor_id']==expected_sensor_id for d in devices):
            raise ValueError('Connect the requested synthetic camera using the demo USB selector')
        camera_id=context['camera_id']
        sensor_id=expected_sensor_id or 'DEMO-'+camera_id
        if not self.all_connected and 'DEMO-'+self.connected!=sensor_id:
            raise ValueError('The connected synthetic Kinect belongs to another camera slot')
        directory=Path(directory); directory.mkdir(parents=True,exist_ok=False)
        pose=self.pose(camera_id)
        is_v2 = camera_type(context['workspace']['cameras'][camera_id])=='kinect_v2'
        dh,dw = (424,512) if is_v2 else (480,640)
        ch,cw = (1080,1920) if is_v2 else (480,640)
        focal,cx,cy = (365.,256.,212.) if is_v2 else (625.,320.,240.)
        color_focal,color_cx,color_cy = (1095.,960.,540.) if is_v2 else (625.,320.,240.)
        offset=.5 if is_v2 else 0
        y,x=np.indices((dh,dw))
        rays=np.stack(((x+offset-cx)/focal,-(y+offset-cy)/focal,np.ones_like(x)),axis=-1)
        denominator=rays@pose.R[2]
        z=-pose.t[2]/denominator
        depth=(z*1000).astype(np.float32) if is_v2 else np.rint(z*1000).astype(np.uint16)
        xyz=(rays*(depth/1000.)[...,None]).astype(np.float32)
        rgb=np.full((ch,cw,3),238,np.uint8)
        round_info=context.get('round',{})
        board=RigidTransform(np.eye(3),np.zeros(3))
        if round_info.get('kind') in ('verify','recalibrate'):
            board=RigidTransform(Rotation.from_euler('z',13,degrees=True).as_matrix(),[.018,-.012,0])
        definition=context['workspace']['shared_frame']
        if context['purpose'] not in ('scene','camera_balls'):
            points=grid_points(definition['spacing_m'],definition['sheet_count'],definition['second_offset_m'])
            for point in points:
                corners=point+np.array([[-.012,-.012,0],[.012,-.012,0],[.012,.012,0],[-.012,.012,0]])
                camera=pose.inverse().apply(board.apply(corners))
                uv=np.column_stack((camera[:,0]/camera[:,2]*color_focal+color_cx,-camera[:,1]/camera[:,2]*color_focal+color_cy))
                cv2.fillConvexPoly(rgb,np.rint(uv).astype(np.int32),(25,29,30))
            # The optional two-sheet demo is not a physical depth simulator for
            # elevated surfaces. Keep that path for real acquisition/tests.
            if definition['sheet_count']!=1:
                raise ValueError('The visual demo supports the default nine-point target; use real capture for two sheets')
        elif context['purpose']=='scene':
            shared=pose.apply(xyz)
            for center,size,height,color in [([.025,.025],.042,.065,[32,132,153]),([.10,.08],.04,.09,[211,140,54])]:
                top_z=(height-pose.t[2])/denominator
                top=pose.apply(rays*top_z[...,None])
                mask=(abs(top[...,0]-center[0])<size/2)&(abs(top[...,1]-center[1])<size/2)
                depth[mask]=np.rint(top_z[mask]*1000).astype(np.uint16)
                if not is_v2: rgb[mask]=color
            xyz=(rays*(depth/1000.)[...,None]).astype(np.float32)
        else:
            # Three actual sphere surfaces and their local supports. No model
            # backend is needed to exercise sequential ball-round capture.
            turn=getattr(self,'camera_ball_round',1)-1
            centers=np.array([[.005,.015,-.035],[.16,.025,-.085],[.075,.17,-.135]])
            centers[:,0]+=.015*np.sin(turn+np.arange(3));centers[:,1]+=.012*np.cos(turn+np.arange(3))
            centers[:,2]-=.012*(turn%3)
            radius=.210/(2*np.pi)
            for center in centers:
                top_z=(center[2]+radius-pose.t[2])/denominator
                top=pose.apply(rays*top_z[...,None])
                mask=(abs(top[...,0]-center[0])<.065)&(abs(top[...,1]-center[1])<.065)
                depth[mask]=np.rint(top_z[mask]*1000).astype(depth.dtype)
                local=pose.inverse().apply(center)
                a=(rays*rays).sum(2);b=rays@local;c=local@local-radius**2
                discriminant=b*b-a*c;nearest=(b-np.sqrt(np.maximum(discriminant,0)))/a
                mask=(discriminant>0)&(nearest>0)&(nearest<depth/1000.)
                depth[mask]=np.rint(nearest[mask]*1000).astype(depth.dtype)
            xyz=(rays*(depth/1000.)[...,None]).astype(np.float32)
            # Color is projected on each camera's native RGB raster separately.
            rgb_rays=np.stack(((np.indices((ch,cw))[1]-color_cx)/color_focal,
                              -(np.indices((ch,cw))[0]-color_cy)/color_focal,np.ones((ch,cw))),axis=-1)
            for center in centers:
                local=pose.inverse().apply(center);a=(rgb_rays*rgb_rays).sum(2);b=rgb_rays@local
                rgb[b*b-a*(local@local-radius**2)>0]=[185,230,40]
        if context['purpose'] in ('scene','camera_balls'):
            shared=pose.apply(xyz)
            if not is_v2:
                rgb[np.linalg.norm(shared[...,:2]-[.057,.057],axis=-1)>.24]=[207,213,209]
            else:
                ry,rx=np.indices((ch,cw))
                rr=np.stack(((rx-color_cx)/color_focal,-(ry-color_cy)/color_focal,np.ones_like(rx)),axis=-1)
                rd=rr@pose.R[2]
                base=pose.apply(rr*(-pose.t[2]/rd)[...,None])
                rgb[np.linalg.norm(base[...,:2]-[.057,.057],axis=-1)>.24]=[207,213,209]
                if context['purpose']=='scene':
                    for center,size,level,color in [([.025,.025],.042,.065,[32,132,153]),([.10,.08],.04,.09,[211,140,54])]:
                        top=pose.apply(rr*((level-pose.t[2])/rd)[...,None])
                        mask=(abs(top[...,0]-center[0])<size/2)&(abs(top[...,1]-center[1])<size/2)
                        rgb[mask]=color
            # A bounded physical tabletop, visible to every synthetic camera.
            # Beyond its edge there is no depth return, rather than an infinite
            # plane with camera-dependent artificial field-of-view boundaries.
            outside=(abs(shared[...,0]-.057)>.20)|(abs(shared[...,1]-.057)>.20)
            depth[outside]=0; xyz[outside]=0
        uv=(np.stack((np.rint((x+offset-cx)/focal*color_focal+color_cx),
                      np.rint((y+offset-cy)/focal*color_focal+color_cy)),axis=-1).astype(np.int32)
            if is_v2 else np.stack((x,y),axis=-1).astype(np.int32))
        if context['purpose']=='robot_target':
            robot_map=RigidTransform(Rotation.from_euler('xyz',[3,-2,5],degrees=True).as_matrix(),[.15,-.12,.10])
            target=robot_map.inverse().apply(self.robot_target_robot_m)
            center=pose.inverse().apply(target)
            cu=int(round(center[0]/center[2]*color_focal+color_cx))
            cv=int(round(-center[1]/center[2]*color_focal+color_cy))
            radius=int(round(.025/center[2]*color_focal))
            if not radius+8<cu<cw-radius-8 or not radius+8<cv<ch-radius-8:
                raise ValueError('Synthetic target is outside the camera view; choose another robot position')
            rgb[:]=[70,75,80]
            cv2.rectangle(rgb,(cu-radius*2,cv-radius*2),(cu+radius*2,cv+radius*2),(238,238,238),-1)
            cv2.circle(rgb,(cu,cv),radius,getattr(self,'target_color_rgb',(15,15,15)),-1)
            patch=(abs(uv[...,0]-cu)<radius*2)&(abs(uv[...,1]-cv)<radius*2)
            depth[patch]=round(center[2]*1000)
            xyz=(rays*(depth/1000.)[...,None]).astype(np.float32)
        paths=[]
        for i in range(pairs):
            if progress: progress.check()
            folder=directory/f'pair_{i}'; folder.mkdir()
            frame=Frame(rgb.copy(),depth.copy(),xyz.copy(),uv.copy(),dict(
                camera_frame=V2_CAMERA_FRAME if is_v2 else FREENECT_CAMERA_FRAME,
                sensor_type='kinect_v2' if is_v2 else 'kinect_v1',
                mapping=V2_MAPPINGS['libfreenect2'] if is_v2 else FREENECT_MAPPING,backend='libfreenect2' if is_v2 else 'libfreenect',
                depth_format='float32_mm_rectified' if is_v2 else 'FREENECT_DEPTH_MM',depth_units='mm',synthetic=True,
                sensor_id=sensor_id,pose_id=pose_id,capture_id=directory.name,frame_id=folder.name,
                depth_timestamp_ms=i*33,color_timestamp_ms=i*33+2,near_mode=False,
                depth_intrinsics=dict(fx=focal,fy=focal,cx=cx,cy=cy),
                color_intrinsics=dict(fx=color_focal,fy=color_focal,cx=color_cx,cy=color_cy)),
                depth.copy() if is_v2 else None)
            path=folder/'frame.npz'; save_frame(path,frame)
            cv2.imwrite(str(folder/'rgb.png'),rgb[...,::-1]); cv2.imwrite(str(folder/'depth_mm.png'),np.rint(depth).astype(np.uint16))
            paths.append(path)
        if progress: progress.log('Synthetic burst saved. These data are for demonstration only.')
        return paths[pairs//2]
