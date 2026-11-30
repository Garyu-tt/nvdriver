//! Direct R02 integer GEMV. Caller supplies output and root scratch buffers.
//! Structural validation is not cryptographic integrity verification.
use crate::{frame::Frame, Error};
pub struct ValidatedGraph<'a> { frame: Frame<'a>, bytes: &'a [u8] }
impl<'a> ValidatedGraph<'a> {
    pub fn new(bytes: &'a [u8]) -> Result<Self, Error> {
        let frame=Frame::parse(bytes)?;
        for r in 0..frame.shape.rows {for c in 0..frame.shape.cols {frame.cell(r,c)?;}}
        Ok(Self {frame,bytes})
    }
    pub fn gemv(&self, x: &[i32], out: &mut [i64], scratch: &mut [i64]) -> Result<(), Error> {
    let bytes=self.bytes;
    let h=&self.frame.shape;
    if x.len()!=h.cols || out.len()!=h.rows || scratch.len()<h.roots {return Err(Error::Bounds);}
    let dot=|row:&[u8]| -> i64 {row.iter().zip(x).map(|(&a,&b)| (a as i8 as i64)*(b as i64)).sum()};
    for k in 0..h.roots {scratch[k]=dot(&bytes[56+k*h.cols..56+(k+1)*h.cols]);}
    let mut p=56+h.roots*h.cols;
    for y in out.iter_mut() {
        if !h.graph { *y=dot(&bytes[p..p+h.cols]);p+=h.cols;continue; }
        let tag=bytes[p];let links=bytes[p+1] as usize;
        let count=u16::from_le_bytes([bytes[p+2],bytes[p+3]]) as usize;p+=4;
        if tag==0 {*y=dot(&bytes[p..p+h.cols]);p+=h.cols;continue;}
        let mut v=0i64;
        for _ in 0..links {
            let k=u16::from_le_bytes([bytes[p],bytes[p+1]]) as usize;
            v+=scratch[k]*(bytes[p+2] as i8 as i64);p+=3;
        }
        for _ in 0..count {
            let c=u16::from_le_bytes([bytes[p],bytes[p+1]]) as usize;
            let d=i16::from_le_bytes([bytes[p+2],bytes[p+3]]) as i64;
            v+=d*(x[c] as i64);p+=4;
        }
        *y=v;
    }
    Ok(())
}
}
pub fn gemv(bytes: &[u8], x: &[i32], out: &mut [i64], scratch: &mut [i64]) -> Result<(), Error> {
    ValidatedGraph::new(bytes)?.gemv(x,out,scratch)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn shared_root() {
        let mut b=[0u8;73];b[..4].copy_from_slice(b"ZBG2");b[4]=1;b[8]=2;b[12]=1;b[16]=2;
        b[56..].copy_from_slice(&[2,3,1,1,1,0,0,0,2,1,0,255,255,0,0,0,0]);
        // One row consumes 11 bytes after the root table; trailing bytes rejected.
        let mut y=[0];let mut s=[0];
        assert!(gemv(&b,&[4,5],&mut y,&mut s).is_err());
        gemv(&b[..69],&[4,5],&mut y,&mut s).unwrap();
        assert_eq!(y,[41]);
        let graph=ValidatedGraph::new(&b[..69]).unwrap();
        graph.gemv(&[1,1],&mut y,&mut s).unwrap();
        assert_eq!(y,[9]);
    }
}
