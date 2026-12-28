from tex import *
C=lambda mode='orbit',**k:('CreateCameraInfo',{'mode':mode,'target_x':0.0,'target_y':0.0,'target_z':0.0,'roll':0.0,'fov':35.0,'zoom':1.0,'camera_type':'perspective',**k})
def tell(n):
    j=json.load(open(f'out/{n}.json',encoding='utf-8')); print('  ',n,json.dumps(j.get('text'))[:900])
O=lambda y,p,d,**k:C('orbit',**{'mode.yaw':y,'mode.pitch':p,'mode.distance':d},**k)
if __name__=='__main__':
    import sys
    cases={'c0':O(0.0,0.0,4.0),'c1':O(35.0,20.0,4.0),'c2':O(35.0,20.0,3.0,target_x=1.0,target_y=.5,target_z=-.25,roll=10.0,fov=50.0,zoom=2.0),'c3':O(90.0,0.0,2.0,camera_type='orthographic')}
    for n,x in cases.items():
        if go(n,[],{'c':x},[('c',0,'cam_'+n)]): tell('cam_'+n)
    for n,x in {'p1':C('look_at',**{'mode.position_x':1.0,'mode.position_y':2.0,'mode.position_z':3.0}),'q1':C('quaternion',**{'mode.position_x':1.0,'mode.position_y':2.0,'mode.position_z':3.0,'mode.quat_x':0.0,'mode.quat_y':0.38268343,'mode.quat_z':0.0,'mode.quat_w':0.92387953})}.items():
        if go(n,[],{'c':x},[('c',0,'cam_'+n)]): tell('cam_'+n)
    if go('angle',[],{'c':('CameraAngle',{'horizontal_angle':45,'vertical_angle':30,'zoom':5.0})},[('c',0,'cam_a'),('c',1,'cam_ap')]): tell('cam_a'); tell('cam_ap')
