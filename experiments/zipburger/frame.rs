//! Allocation-free structural reader for R02 frames. Integrity verification is separate.
use crate::{header, Error, Header};

pub struct Frame<'a> { bytes: &'a [u8], pub shape: Header }
impl<'a> Frame<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        let shape = header(bytes)?;
        let f = Self { bytes, shape };
        if f.shape.graph {
            let mut p = 56 + f.shape.roots * f.shape.cols;
            for _ in 0..f.shape.rows { p = f.row_end(p)?; }
            if p != bytes.len() { return Err(Error::Length); }
        }
        Ok(f)
    }
    fn row_end(&self, p: usize) -> Result<usize, Error> {
        let h = self.bytes.get(p..p+4).ok_or(Error::Length)?;
        let links = h[1] as usize;
        let count = u16::from_le_bytes([h[2],h[3]]) as usize;
        if h[0] == 0 {
            if links != 0 || count != 0 { return Err(Error::Header); }
            let end = p+4+self.shape.cols;
            return if end <= self.bytes.len() { Ok(end) } else { Err(Error::Length) };
        }
        if h[0]!=1 || !(1..=2).contains(&links) || count>self.shape.cols { return Err(Error::Header); }
        let end=p+4+3*links+4*count;
        let data=self.bytes.get(p+4..end).ok_or(Error::Length)?;
        let mut previous_root=None;
        for edge in data[..3*links].chunks_exact(3) {
            let root=u16::from_le_bytes([edge[0],edge[1]]) as usize;
            if root>=self.shape.roots || previous_root==Some(root) || !matches!(edge[2] as i8,1|-1|2|-2|4|-4) { return Err(Error::Header); }
            previous_root=Some(root);
        }
        let mut previous_col=None;
        for residual in data[3*links..].chunks_exact(4) {
            let col=u16::from_le_bytes([residual[0],residual[1]]) as usize;
            let delta=i16::from_le_bytes([residual[2],residual[3]]);
            if col>=self.shape.cols || previous_col.map_or(false, |v| col<=v) || delta==0 { return Err(Error::Header); }
            previous_col=Some(col);
        }
        Ok(end)
    }
    pub fn cell(&self,row:usize,col:usize)->Result<i8,Error>{
        if row>=self.shape.rows || col>=self.shape.cols {return Err(Error::Bounds);}
        if !self.shape.graph {return Ok(self.bytes[56+row*self.shape.cols+col] as i8);}
        let mut p=56+self.shape.roots*self.shape.cols;
        for _ in 0..row {p=self.row_end(p)?;}
        if self.bytes[p]==0 {return Ok(self.bytes[p+4+col] as i8);}
        let links=self.bytes[p+1] as usize;
        let end=self.row_end(p)?;
        let mut value=0i32;
        for e in self.bytes[p+4..p+4+links*3].chunks_exact(3){
            let root=u16::from_le_bytes([e[0],e[1]]) as usize;
            value+=(self.bytes[56+root*self.shape.cols+col] as i8 as i32)*(e[2] as i8 as i32);
        }
        for r in self.bytes[p+4+links*3..end].chunks_exact(4){
            if u16::from_le_bytes([r[0],r[1]]) as usize==col {value+=i16::from_le_bytes([r[2],r[3]]) as i32;break;}
        }
        i8::try_from(value).map_err(|_|Error::Bounds)
    }
}
