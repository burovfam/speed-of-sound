
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from pathlib import Path
from io import BytesIO
import shutil

R=8.314462618
FS=500000  # частота осциллографа
M=np.array([28.0134,31.9988,39.948,44.0095,18.01528])/1000
m=np.array([5,5,3,6,6])  
CV=m*R/2
CP=(m+2)*R/2
TT=np.array([20,22,24,26,28,30])
PP=np.array([2336.8,2642.4,2982.4,3360.0,3778.5,4241.7])

def saturation_pressure(T):
    
    if 20 <= T <= 30:
        return float(np.interp(T, TT, PP))
    if not 0 <= T <= 50:
        raise ValueError('Допустимая температура 0–50 °C')
    return 610.94*np.exp(17.625*T/(243.04+T))

def humidity(T,RH):
    if not 0<=RH<=100:
        raise ValueError('RH от 0 до 100%.')
    return RH/100*saturation_pressure(T)*M[-1]/(R*(T+273.15))*1000

def sound_speed(T,H,C,P=101325, literal=True):
   
    x=np.asarray(C,dtype=float)/100
    w=H/1000*R*(T+273.15)/(M[-1]*P)
    if not 0<=w<1 or np.any((x<0)|(x>0.2098)):
        raise ValueError('Недопустимый состав')
   
    q=np.stack([np.full_like(x,.7809),.2098-x,np.full_like(x,.0093),x,np.zeros_like(x)],axis=-1)*(1-w)
    q[...,4]=w
    mass=q@M
  
    weights=M if literal else np.ones(5)
    gamma=(q@(weights*CP))/(q@(weights*CV))
    return np.sqrt(gamma*R*(T+273.15)/mass)

def parse(blob):
    for sep in [r'[,;\s]+']:
        df=pd.read_csv(BytesIO(blob),sep=sep,header=None,engine='python',comment='#')
        a=df.apply(pd.to_numeric,errors='coerce').dropna(how='all').to_numpy(float)
        if a.shape[0] and np.isfinite(a).all(): return a
    raise ValueError('Нужны числовые столбцы ADC без пропусков')

def upload(label):
    from google.colab import files
    print(label+': загрузите один файл 5000×2 или два файла по 5000 значений (ch0, ch1).')
    d=files.upload(); a=[parse(v) for v in d.values()]
    if len(a)==1:
        z=a[0]; z=z.T if z.shape==(2,5000) else z
    elif len(a)==2:
        names=list(d); print('Файлы:',names)
        z=np.column_stack([v.ravel() for v in a])
    else: raise ValueError('Нужен один или два файла')
    if z.shape!=(5000,2): raise ValueError(f'Ожидается 5000×2, получено {z.shape}')
    return z

def grid(ax):
    ax.minorticks_on(); ax.grid(which='major',color='black',alpha=.45); ax.grid(which='minor',color='gray',alpha=.2)

def save(fig,out,name):
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(out/f'{name}.{ext}',dpi=300)
    plt.show(); plt.close(fig)

def first_peak(y,baseline=100):
    b=np.mean(y[:baseline]); z=y-b
    noise=np.std(z[:baseline]); threshold=max(6*noise,.08*np.max(np.abs(z)))
    peaks,_=find_peaks(np.abs(z),height=threshold,prominence=threshold/2)
    peaks=peaks[peaks>=baseline]
    if not len(peaks): raise ValueError('Первый пик не найден; проверьте запись и фон')
    return z,int(peaks[0])

def front(z,k):
   
    if z[k]==0: raise ValueError('Нулевая амплитуда выбранного пика')
    v=z/z[k]; j=k-1
    while j>=0 and v[j]>=.5: j-=1
    if j<0: raise ValueError('Передний фронт отсутствует')
    return j+(.5-v[j])/(v[j+1]-v[j]),v

def process(data,L,out,name):
    t=np.arange(len(data))/FS*1000
    fig,ax=plt.subplots(figsize=(10,5)); ax.plot(t,data[:,0],'b',label='ch0'); ax.plot(t,data[:,1],'r',label='ch1'); ax.set(xlabel='t, мс',ylabel='Показания АЦП'); grid(ax); ax.legend(); save(fig,out,name+'_raw')
    zs=[]; ks=[]
    for i in range(2):
        z,k=first_peak(data[:,i]); zs.append(z); ks.append(k)
    print(name,'автоматически найденные первые пики:',ks)
    print('Проверьте их на исходном графике. Enter — принять, либо два индекса через пробел.')
    s=input().strip()
    if s: ks=list(map(int,s.split()))
    if len(ks)!=2 or any(not 1<=k<len(data) for k in ks): raise ValueError('Неверные индексы')
    f0,v0=front(zs[0],ks[0]); f1,v1=front(zs[1],ks[1]); shift=f1-f0
    if shift==0: raise ValueError('Нулевая задержка')
    delay=abs(shift)/FS; c=L/delay
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for ax,ys,title in zip(axs.flat[:3],[data.T,zs,[v0,v1]],['A. Исходные сигналы','B. Вычитание фона','C. Нормировка по первым пикам']):
        for i,y in enumerate(ys): ax.plot(t,y,['b','r'][i]);
        ax.set(title=title,xlabel='t, мс'); grid(ax)
    ax=axs.flat[3]; ax.plot(t-f0/FS*1000,v0,'b'); ax.plot(t-f1/FS*1000,v1,'r'); ax.axhline(.5,color='gray',ls=':'); ax.axvline(0,color='gray',ls=':'); ax.set(title='D. Совмещение передних фронтов',xlabel='t, мс',xlim=(-.2,.8)); grid(ax); save(fig,out,name+'_stages')
    fig,ax=plt.subplots(figsize=(10,5)); ax.plot(t,v0,'b',label='ch0'); ax.plot(t-shift/FS*1000,v1,'r',label='ch1 (сдвинут)'); ax.set(xlabel='t, мс',ylabel='Нормированная амплитуда',title=f'Δt = {delay*1000:.4f} мс'); grid(ax); ax.legend(); save(fig,out,name+'_aligned')
    pd.DataFrame({'t_ms':t,'ch0':data[:,0],'ch1':data[:,1]}).to_csv(out/f'{name}_adc.csv',index=False)
    if not 300<c<400: print('ВНИМАНИЕ: скорость вне ожидаемого диапазона; проверьте пики.')
    return c,delay,shift

def main():
    out=Path('sound_results'); out.mkdir(exist_ok=True)
    L=float(input('Расстояние, м [1.158]: ') or 1.158); P=float(input('Давление, Па [101325]: ') or 101325)
    if L<=0 or P<=0: raise ValueError('L и P должны быть положительными')
    T0=20.5; RH=35.9
    T1=float(input('Температура газа в трубе, °C [34 — оценка, не измерение]: ') or 34)
    print('Внимание: 34 °C — оценка температуры у рта, а не измерение в трубе.')
    C=np.linspace(0,5,1001); rows=[]; curves=[]
    for name,T,rh in [('room',T0,RH),('lungs',T1,100)]:
        H=humidity(T,rh); v=sound_speed(T,H,C,P); a,b=np.polyfit(v,C,1); err=np.max(abs(a*v+b-C)); curves.append(v)
        rows.append(dict(medium=name,T_C=T,RH_percent=rh,H_g_m3=H,p_sat_Pa=saturation_pressure(T),pressure_Pa=P,distance_m=L,fs_Hz=FS,temperature_status='measured' if name=='room' else 'assumed_or_user_supplied',a=a,b=b,max_fit_error_pp=err))
        print(f'{name}: C = {a:.8f} c + {b:.8f}; max ошибка МНК {err:.5f} п.п.')
    def theory(final=False):
        fig,ax=plt.subplots(figsize=(8,8))
        for i,(v,row) in enumerate(zip(curves,rows)):
            color=['tab:blue','tab:orange'][i]; ax.plot(C,v,color=color,label=['Атмосферный','Выдыхаемый (100%)'][i]); ax.plot(C,(C-row['b'])/row['a'],color=color,ls='--',alpha=.5)
            if final:
                x=row['CO2_dry_percent']; y=row['speed_m_s']; ax.scatter(x,y,color=['purple','red'][i],zorder=5); ax.hlines(y,min(0,x),x,color=color,ls=':'); ax.vlines(x,min(min(vv) for vv in curves),y,color=color,ls=':')
        ax.set(xlabel='Концентрация CO₂ в сухом воздухе, %',ylabel='Скорость звука, м/с'); ax.set_xlim(0,5) if not final else ax.set_xlim(min(0,*(r['CO2_dry_percent'] for r in rows))-.1,max(5,*(r['CO2_dry_percent'] for r in rows))+.1); grid(ax); ax.legend(); save(fig,out,'final_graph' if final else 'analytical_graph')
    theory(); pd.DataFrame({'CO2_dry_percent':C,'room_m_s':curves[0],'lungs_m_s':curves[1]}).to_csv(out/'theory.csv',index=False)
    for row in rows:
        name=row['medium']; data=upload(name); c,delay,shift=process(data,L,out,name); x=row['a']*c+row['b']; w=row['H_g_m3']/1000*R*(row['T_C']+273.15)/(M[-1]*P)
        row.update(speed_m_s=c,delay_ms=delay*1000,shift_samples=shift,CO2_dry_percent=x,CO2_wet_percent=x*(1-w),within_fit_range=0<=x<=5)
        if not 0<=x<=5: print('ВНИМАНИЕ: концентрация вне интервала аппроксимации; результат экстраполирован.')
    theory(True)
   
    sensitivity=[]
    fig,ax=plt.subplots(figsize=(8,8))
    for temp in sorted(set([20.5,25,30,34,T1])):
        h=humidity(temp,100); v=sound_speed(temp,h,C,P)
        a,b=np.polyfit(v,C,1); x=a*rows[1]['speed_m_s']+b
        sensitivity.append(dict(T_C=temp,H_g_m3=h,a=a,b=b,CO2_dry_percent=x,within_fit_range=0<=x<=5))
        ax.plot(C,v,label=f'{temp:g} °C')
    ax.axhline(rows[1]['speed_m_s'],color='black',ls=':',label='Измеренная скорость')
    ax.set(xlabel='CO₂ в сухом воздухе, %',ylabel='Скорость звука, м/с',xlim=(0,5)); grid(ax); ax.legend(); save(fig,out,'temperature_sensitivity')
    pd.DataFrame(sensitivity).to_csv(out/'temperature_sensitivity.csv',index=False)
    print(pd.DataFrame(sensitivity).to_string(index=False))
    df=pd.DataFrame(rows); print(df.to_string(index=False)); df.to_csv(out/'results.csv',index=False)
    archive=shutil.make_archive('sound_results','zip',out)
    from google.colab import files
    files.download(archive)

if __name__=='__main__': main()
