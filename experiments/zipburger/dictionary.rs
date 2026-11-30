//! Exact shared mantissa dictionary. Scale remains per logical block.
use crate::mxfp4::gguf_block_dot;
pub struct BlockRef { pub basis: u32, pub scale: u8 }
pub fn encode(weights: &[u8], bases: &mut [[u8;16]], refs: &mut [BlockRef]) -> Option<usize> {
    if weights.len()%17!=0 || refs.len()!=weights.len()/17 || weights.chunks_exact(17).any(|b|b[0]==255) {return None;}
    let mut used=0usize;
    for (b,r) in weights.chunks_exact(17).zip(refs.iter_mut()) {
        let k=match bases[..used].iter().position(|v|v.as_slice()==&b[1..]) {
            Some(k)=>k,
            None=>{if used>=bases.len() || used>u32::MAX as usize{return None;} bases[used].copy_from_slice(&b[1..]);used+=1;used-1}
        };
        *r=BlockRef{basis:k as u32,scale:b[0]};
    }
    Some(used)
}
pub fn dot(bases:&[[u8;16]], r:&BlockRef, x:&[f64])->Option<f64>{
    let mut b=[0u8;17];b[0]=r.scale;b[1..].copy_from_slice(bases.get(r.basis as usize)?);
    gguf_block_dot(&b,x)
}
pub fn packed_size(bases:usize,blocks:usize)->Option<usize>{
    bases.checked_mul(16)?.checked_add(blocks.checked_mul(5)?)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn shared_mantissas(){
        let mut w=[0u8;34];w[0]=127;w[17]=128;w[1]=0x21;w[18]=0x21;
        let mut bases=[[0;16];2];let mut refs=[BlockRef{basis:0,scale:0},BlockRef{basis:0,scale:0}];
        assert_eq!(encode(&w,&mut bases,&mut refs),Some(1));
        let x=[1.0;32];
        for (b,r) in w.chunks_exact(17).zip(refs.iter()){
            assert_eq!(dot(&bases[..1],r,&x),gguf_block_dot(b,&x));
        }
        assert_eq!(packed_size(1,2),Some(26));
    }
}

/// Caller-owned open-addressed index. Zero means empty, otherwise basis index + 1.
/// Keep load <= 50%. Exact comparison resolves hash collisions.
pub fn encode_indexed(weights:&[u8], bases:&mut [[u8;16]], refs:&mut [BlockRef], slots:&mut [u32])->Option<usize>{
    if weights.len()%17!=0 || refs.len()!=weights.len()/17 || !slots.len().is_power_of_two() || slots.len()<2 || weights.chunks_exact(17).any(|b|b[0]==255){return None;}
    slots.fill(0);
    let mut used=0usize;
    for (b,r) in weights.chunks_exact(17).zip(refs.iter_mut()){
        let mut hash=0xcbf29ce484222325u64;
        for &v in &b[1..]{hash=(hash ^ v as u64).wrapping_mul(0x100000001b3);}
        let mut p=hash as usize & (slots.len()-1);
        let k=loop{
            let entry=slots[p];
            if entry==0{
                if used>=bases.len() || used>=slots.len()/2 || used>=u32::MAX as usize{return None;}
                bases[used].copy_from_slice(&b[1..]);
                slots[p]=(used+1) as u32;
                used+=1;
                break used-1;
            }
            let k=(entry-1) as usize;
            if bases[k].as_slice()==&b[1..]{break k;}
            p=(p+1)&(slots.len()-1);
        };
        *r=BlockRef{basis:k as u32,scale:b[0]};
    }
    Some(used)
}
/// True only when the serialized dictionary payload is strictly smaller.
pub fn beneficial(bases:usize,blocks:usize)->bool{
    match (packed_size(bases,blocks),blocks.checked_mul(17)){(Some(a),Some(b))=>a<b,_=>false}
}
#[cfg(test)]
mod indexed_tests{
    use super::*;
    #[test] fn matches_linear(){
        let mut w=[0u8;68];w[0]=127;w[17]=128;w[34]=127;w[51]=126;w[35]=1;
        let mut a=[[0;16];4];let mut b=a;
        let mut ra=core::array::from_fn::<_,4,_>(|_|BlockRef{basis:0,scale:0});
        let mut rb=core::array::from_fn::<_,4,_>(|_|BlockRef{basis:0,scale:0});
        assert_eq!(encode(&w,&mut a,&mut ra),Some(2));
        assert_eq!(encode_indexed(&w,&mut b,&mut rb,&mut [0;8]),Some(2));
        assert_eq!(a,b);
        for (a,b) in ra.iter().zip(rb.iter()){assert_eq!((a.basis,a.scale),(b.basis,b.scale));}
        assert!(beneficial(2,4));assert!(!beneficial(4,4));
    }
}

pub fn index_width(bases:usize)->Option<usize>{
    if bases==0 {None} else if bases<=256 {Some(1)} else if bases<=65536 {Some(2)} else if (bases-1)<=u32::MAX as usize {Some(4)} else {None}
}
pub fn adaptive_size(bases:usize,blocks:usize)->Option<usize>{
    bases.checked_mul(16)?.checked_add(blocks.checked_mul(index_width(bases)?+1)?)
}
pub fn pack_refs(refs:&[BlockRef],bases:usize,out:&mut [u8])->Option<()>{
    let w=index_width(bases)?;
    if out.len()!=refs.len().checked_mul(w+1)? || refs.iter().any(|r|r.basis as usize>=bases || r.scale==255){return None;}
    for (r,d) in refs.iter().zip(out.chunks_exact_mut(w+1)){
        d[..w].copy_from_slice(&r.basis.to_le_bytes()[..w]);d[w]=r.scale;
    }
    Some(())
}
pub fn unpack_ref(bytes:&[u8],bases:usize)->Option<BlockRef>{
    let w=index_width(bases)?;
    if bytes.len()!=w+1 || bytes[w]==255{return None;}
    let mut raw=[0u8;4];raw[..w].copy_from_slice(&bytes[..w]);
    let basis=u32::from_le_bytes(raw);
    if basis as usize>=bases{return None;}
    Some(BlockRef{basis,scale:bytes[w]})
}
#[cfg(test)]
mod packing_tests{
    use super::*;
    #[test] fn widths(){
        for (n,w) in [(1,1),(256,1),(257,2),(65536,2),(65537,4)]{
            assert_eq!(index_width(n),Some(w));
            let r=BlockRef{basis:(n-1) as u32,scale:127};
            let mut b=[0u8;5];
            pack_refs(core::slice::from_ref(&r),n,&mut b[..w+1]).unwrap();
            let q=unpack_ref(&b[..w+1],n).unwrap();
            assert_eq!((q.basis,q.scale),(r.basis,r.scale));
        }
        assert_eq!(adaptive_size(1,2),Some(20));
        assert!(unpack_ref(&[1,127],1).is_none());
    }
}
